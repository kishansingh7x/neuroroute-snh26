"""Bounded max_hops=2 6-component DAG orchestrator with live SSE streaming."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from backend.app.config import AppConfig, get_config
from backend.app.dag.crag import CragResult, HybridCragRetriever
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.math_tool import evaluate_math_query
from backend.app.dag.multimodal import MultimodalHandler, MultimodalResult
from backend.app.dag.verifier import CrossModelVerifier, VerificationResult
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway, ProviderGatewayError, ProviderResponse
from backend.app.router.bandit import LinUCBBandit
from backend.app.router.onnx_clf import ZeroLLMPreRouter
from backend.app.schemas import (
    CragGrade,
    ErrorEvent,
    GateCheckEvent,
    InferRequest,
    InferResponse,
    NodeCompleteEvent,
    NodeStartEvent,
    RouteDecisionEvent,
    TelemetryResult,
    TokenDeltaEvent,
    format_sse_event,
)
from backend.app.telemetry.otel import TelemetryRecorder

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DagServices:
    config: AppConfig
    gateway: ProviderGateway
    cache: SemanticCache
    telemetry: TelemetryRecorder
    pre_router: ZeroLLMPreRouter
    crag: HybridCragRetriever
    bandit: LinUCBBandit
    gate: MultiSignalConfidenceGate
    multimodal: MultimodalHandler
    verifier: CrossModelVerifier


def build_dag_services(config: AppConfig | None = None, client: httpx.AsyncClient | None = None) -> DagServices:
    """Construct shared runtime services using backend/config.json paths (one shared HTTP client)."""
    cfg = config or get_config()
    gateway = ProviderGateway(config=cfg, client=client)
    cache = SemanticCache(config=cfg)
    telemetry = TelemetryRecorder(config=cfg)
    pre_router = ZeroLLMPreRouter(config=cfg)
    pre_router.warmup()
    crag = HybridCragRetriever(config=cfg, encoder=pre_router.semantic.encoder)
    bandit = LinUCBBandit(config=cfg)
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


def _chunk_text(text: str, chunk_size: int = 48) -> list[str]:
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _format_served_by(provider: str, model: str) -> str:
    return f"{provider}/{model}"


class DagExecutor:
    """Executes the 6-component DAG with bounded max_hops=2 and live SSE events."""

    def __init__(
        self,
        services: DagServices,
        *,
        enable_cache: bool = True,
        enable_bandit: bool = True,
    ) -> None:
        self.s = services
        self.enable_cache = enable_cache
        self.enable_bandit = enable_bandit

    async def run_stream(self, request: InferRequest) -> AsyncIterator[str]:
        """Yield formatted SSE events ending with final_result or error (never a crashed stream)."""
        trace_id = str(uuid.uuid4())
        try:
            async for frame in self._run_stream(request, trace_id):
                yield frame
        except Exception as exc:  # noqa: BLE001 - last-resort guard so the client always gets an error event
            logger.exception("DAG execution failed (trace_id=%s)", trace_id)
            yield format_sse_event(
                "error",
                ErrorEvent(
                    trace_id=trace_id,
                    code="INTERNAL_ERROR",
                    message=f"Internal error ({type(exc).__name__}); see server logs for trace_id {trace_id}",
                    failover_attempted=False,
                ),
            )

    async def _run_stream(self, request: InferRequest, trace_id: str) -> AsyncIterator[str]:
        t_start = time.perf_counter()
        cfg = self.s.config
        preset_cfg = cfg.presets[request.preset]
        media_digest = (
            hashlib.sha256(request.media.data_base64.encode("utf-8")).hexdigest()
            if request.media is not None
            else None
        )

        # 1. Zero-LLM Pre-Router (<15 ms)
        # CPU-bound local work runs off the event loop so concurrent requests do not block each other.
        pre = await asyncio.to_thread(self.s.pre_router.route, request.query, request.media)

        # 2. Prompt-hash & category-aware semantic cache lookup
        cached = (
            await asyncio.to_thread(
                self.s.cache.lookup,
                query=request.query,
                category=pre.domain,
                preset=request.preset,
                media_digest=media_digest,
            )
            if self.enable_cache
            else None
        )
        if cached is not None:
            cached_tel = dict(cached.payload["telemetry"])
            cached_provider = str(cached_tel.get("provider", "cache"))
            cached_model = str(cached_tel.get("gen_ai_request_model", "cache"))
            cached_served_by = cached.payload.get("served_by") or cached_tel.get("served_by") or _format_served_by(
                cached_provider, cached_model
            )
            cached_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            cached_resp = InferResponse.model_validate(
                {
                    **cached.payload,
                    "trace_id": trace_id,
                    "served_by": cached_served_by,
                    "failover_reason": None,
                    "cache_hit": True,
                    "hops_used": 0,
                    "provider_failover": False,
                    "telemetry": {
                        **cached_tel,
                        "served_by": cached_served_by,
                        "failover_reason": None,
                        "provider_failover": False,
                        "cost_is_estimated": False,
                        "attempt_count": 1,
                        "tpm_wait_ms": 0.0,
                        "queue_wait_ms": 0.0,
                        "retry_wait_ms": 0.0,
                        "service_ms": cached_latency_ms,
                        "pre_router_ms": pre.pre_router_ms,
                        "total_latency_ms": cached_latency_ms,
                        "cost_usd": 0.0,
                    },
                }
            )
            self.s.telemetry.record_genai_span(
                span_name="dag.cache_hit",
                app_trace_id=trace_id,
                model=cached_resp.telemetry.gen_ai_request_model,
                provider=cached_resp.telemetry.provider,
                input_tokens=0,
                output_tokens=0,
                latency_ms=cached_resp.telemetry.total_latency_ms,
                cost_usd=0.0,
                cache_hit=True,
                provider_failover=False,
                extra_attributes={
                    "neuroroute.preset": request.preset,
                    "neuroroute.domain": pre.domain,
                    "neuroroute.pre_router_ms": pre.pre_router_ms,
                    "neuroroute.served_by": cached_served_by,
                    "neuroroute.attempt_count": 1,
                    "neuroroute.cost_is_estimated": False,
                },
            )
            for delta in _chunk_text(cached_resp.answer):
                yield format_sse_event("token_delta", TokenDeltaEvent(trace_id=trace_id, delta=delta))
            yield format_sse_event("final_result", cached_resp)
            return

        # 3. Contextual Bandit arm selection
        requires_rag_or_risk = pre.domain in ("rag_multihop", "multimodal_high_risk")
        if self.enable_bandit:
            bandit_sel = self.s.bandit.select_arm(
                complexity_score=pre.complexity_score,
                router_confidence=pre.confidence,
                router_margin=pre.margin,
                preset=request.preset,
                requires_rag_or_high_risk=requires_rag_or_risk,
            )
            selected_arm = bandit_sel.arm
            selected_features = bandit_sel.features
        else:
            selected_arm = (
                pre.recommended_node
                if pre.recommended_node in cfg.bandit.arms
                else ("tier_2_mid" if pre.recommended_node == "crag_rag" else "tier_1_small")
            )
            selected_features = []
        yield format_sse_event(
            "route_decision",
            RouteDecisionEvent(
                trace_id=trace_id,
                pre_router_ms=pre.pre_router_ms,
                router_source=pre.router_source,
                complexity_score=pre.complexity_score,
                bandit_arm=selected_arm,
                preset=request.preset,
                domain=pre.domain,
                confidence=pre.confidence,
                margin=pre.margin,
            ),
        )

        execution_path: list[str] = [f"router:{pre.router_source}"]
        total_in = 0
        total_out = 0
        total_cost = 0.0
        any_failover = False
        last_failover_reason: str | None = None
        cost_is_estimated = False
        attempt_count = 0
        total_tpm_wait_ms = 0.0
        total_queue_wait_ms = 0.0
        total_retry_wait_ms = 0.0
        total_service_ms = 0.0
        winning_model = cfg.tier_routing.get(selected_arm, cfg.tier_routing["tier_1_small"])
        winning_provider = cfg.models[winning_model].provider
        tool_exit_code: int | None = None
        crag_grade: CragGrade | None = None
        crag_result: CragResult | None = None
        grounding_context: str | None = None
        answer = ""
        last_finish_reason: str | None = None
        total_reasoning_tokens = 0
        last_reasoning_effort: str | None = None
        last_truncated = False
        any_truncated = False
        current_tier = selected_arm
        hop = 1
        # Bandit credit: the tier that actually produced the hop-1 answer, and whether that answer passed.
        hop1_executed_tier: str | None = None
        hop1_passed = False

        def _record_llm_step(resp: ProviderResponse, *, update_winner: bool = True) -> None:
            nonlocal total_in, total_out, total_cost, any_failover, last_failover_reason
            nonlocal cost_is_estimated, attempt_count, total_tpm_wait_ms, total_queue_wait_ms
            nonlocal total_retry_wait_ms, total_service_ms, winning_model, winning_provider
            nonlocal last_finish_reason, total_reasoning_tokens, last_reasoning_effort
            nonlocal last_truncated, any_truncated
            last_truncated = resp.truncated
            any_truncated = any_truncated or resp.truncated
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            total_cost += resp.cost_usd
            last_finish_reason = resp.finish_reason
            total_reasoning_tokens += resp.reasoning_tokens
            if resp.reasoning_effort is not None:
                last_reasoning_effort = resp.reasoning_effort
            any_failover = any_failover or resp.provider_failover
            if resp.failover_reason:
                last_failover_reason = resp.failover_reason
            cost_is_estimated = cost_is_estimated or resp.cost_is_estimated
            attempt_count += max(1, len(resp.attempts))
            total_tpm_wait_ms += resp.tpm_wait_ms
            total_queue_wait_ms += resp.queue_wait_ms
            total_retry_wait_ms += resp.retry_wait_ms
            total_service_ms += resp.service_ms
            if update_winner:
                winning_model = resp.model
                winning_provider = resp.provider

        def _record_mm_step(mm: MultimodalResult) -> None:
            nonlocal total_in, total_out, total_cost, any_failover, last_failover_reason
            nonlocal cost_is_estimated, attempt_count, total_tpm_wait_ms, total_queue_wait_ms
            nonlocal total_retry_wait_ms, total_service_ms, winning_model, winning_provider
            total_in += mm.input_tokens
            total_out += mm.output_tokens
            total_cost += mm.cost_usd
            any_failover = any_failover or mm.provider_failover
            if mm.failover_reason:
                last_failover_reason = mm.failover_reason
            cost_is_estimated = cost_is_estimated or mm.cost_is_estimated
            attempt_count += max(1, mm.attempt_count)
            total_tpm_wait_ms += mm.queue_wait_ms
            total_queue_wait_ms += mm.queue_wait_ms
            total_retry_wait_ms += mm.retry_wait_ms
            total_service_ms += mm.service_ms
            winning_model = mm.model
            winning_provider = mm.provider

        def _record_verifier_step(ver: VerificationResult) -> None:
            nonlocal total_in, total_out, total_cost, any_failover, last_failover_reason
            nonlocal cost_is_estimated, attempt_count, total_tpm_wait_ms, total_queue_wait_ms
            nonlocal total_retry_wait_ms, total_service_ms
            total_in += ver.input_tokens
            total_out += ver.output_tokens
            total_cost += ver.cost_usd
            any_failover = any_failover or ver.provider_failover
            if ver.failover_reason:
                last_failover_reason = ver.failover_reason
            cost_is_estimated = cost_is_estimated or ver.cost_is_estimated
            attempt_count += max(1, ver.attempt_count)
            total_tpm_wait_ms += ver.queue_wait_ms
            total_queue_wait_ms += ver.queue_wait_ms
            total_retry_wait_ms += ver.retry_wait_ms
            total_service_ms += ver.service_ms

        try:
            # Unsafe input caught in Stage A guard -> reject deterministically on Hop 1
            if pre.unsafe_input:
                execution_path.append("math_tool")
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="math_tool",
                        provider="local_sandbox",
                        model="sympy_ast",
                    ),
                )
                math_res = await asyncio.to_thread(evaluate_math_query, request.query)
                tool_exit_code = math_res.exit_code
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="math_tool",
                        latency_ms=math_res.latency_ms,
                        status="failed",
                        tool_exit_code=tool_exit_code,
                    ),
                )
                gate_eval = self.s.gate.evaluate(
                    hop=1,
                    answer="",
                    current_tier=current_tier,
                    preset=request.preset,
                    router_margin=pre.margin,
                    router_confidence=pre.confidence,
                    tool_exit_code=tool_exit_code,
                )
                yield format_sse_event(
                    "gate_check",
                    GateCheckEvent(
                        trace_id=trace_id,
                        hop=1,
                        passed=gate_eval.passed,
                        signals=gate_eval.signals,
                        escalate_to=gate_eval.escalate_to,
                    ),
                )
                served_by = _format_served_by("local_sandbox", "sympy_ast")
                final_resp = InferResponse(
                    trace_id=trace_id,
                    answer="Request rejected by deterministic security sandbox (unsafe expression).",
                    served_by=served_by,
                    failover_reason=None,
                    preset=request.preset,
                    cache_hit=False,
                    hops_used=1,
                    execution_path=execution_path,
                    provider_failover=False,
                    confidence_gate=gate_eval.confidence_gate,
                    telemetry=TelemetryResult(
                        gen_ai_request_model="sympy_ast",
                        provider="local_sandbox",
                        served_by=served_by,
                        failover_reason=None,
                        provider_failover=False,
                        cost_is_estimated=False,
                        attempt_count=1,
                        tpm_wait_ms=0.0,
                        queue_wait_ms=0.0,
                        retry_wait_ms=0.0,
                        service_ms=round(math_res.latency_ms, 3),
                        pre_router_ms=pre.pre_router_ms,
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                    ),
                )
                yield format_sse_event("final_result", final_resp)
                return

            # --- HOP 1: Primary Branch Execution ---
            if request.media is not None:
                is_audio = request.media.mime_type.startswith("audio/")
                mm_node = "multimodal_audio" if is_audio else "multimodal_vision"
                mm_model = cfg.tier_routing["audio" if is_audio else "vision"]
                mm_prov = cfg.models[mm_model].provider
                execution_path.append(mm_node)
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=mm_node,
                        provider=mm_prov,
                        model=mm_model,
                    ),
                )
                mm_res = await self.s.multimodal.process(request.query, request.media)
                _record_mm_step(mm_res)
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=mm_node,
                        latency_ms=mm_res.latency_ms,
                        status="ok",
                    ),
                )
                if is_audio:
                    # Synthesize query response over Whisper transcript using selected tier
                    synth_tier = "tier_1_small" if request.preset == "edge_low_latency" else current_tier
                    synth_model = cfg.tier_routing[synth_tier]
                    synth_prov = cfg.models[synth_model].provider
                    execution_path.append(synth_tier)
                    yield format_sse_event(
                        "node_start",
                        NodeStartEvent(
                            trace_id=trace_id,
                            hop=1,
                            node_id=synth_tier,
                            provider=synth_prov,
                            model=synth_model,
                        ),
                    )
                    llm_resp = await self.s.gateway.generate(
                        model_id=synth_model,
                        messages=[
                            {"role": "system", "content": "Answer concisely using the audio transcript."},
                            {"role": "user", "content": f"Query: {request.query}\nTranscript: {mm_res.text}"},
                        ],
                        reasoning_effort=cfg.resolve_reasoning_effort(synth_model, request.preset),
                    )
                    _record_llm_step(llm_resp)
                    answer = llm_resp.text
                    yield format_sse_event(
                        "node_complete",
                        NodeCompleteEvent(
                            trace_id=trace_id,
                            hop=1,
                            node_id=synth_tier,
                            latency_ms=llm_resp.latency_ms,
                            status="ok",
                        ),
                    )
                else:
                    answer = mm_res.text

            elif pre.recommended_node == "math_tool":
                execution_path.append("math_tool")
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="math_tool",
                        provider="local_sandbox",
                        model="sympy_ast",
                    ),
                )
                math_res = await asyncio.to_thread(evaluate_math_query, request.query)
                tool_exit_code = math_res.exit_code
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="math_tool",
                        latency_ms=math_res.latency_ms,
                        status="ok" if math_res.ok else "failed",
                        tool_exit_code=tool_exit_code,
                    ),
                )
                if math_res.ok and math_res.result is not None:
                    answer = math_res.result
                    winning_model = "sympy_ast"
                    winning_provider = "local_sandbox"
                    attempt_count += 1
                    total_service_ms += math_res.latency_ms
                else:
                    # Unparsed word problem -> fall back cleanly to LLM tier on Hop 1
                    tool_exit_code = None
                    execution_path.append(current_tier)
                    m_id = cfg.tier_routing[current_tier]
                    yield format_sse_event(
                        "node_start",
                        NodeStartEvent(
                            trace_id=trace_id,
                            hop=1,
                            node_id=current_tier,
                            provider=cfg.models[m_id].provider,
                            model=m_id,
                        ),
                    )
                    llm_resp = await self.s.gateway.generate(
                        model_id=m_id,
                        messages=[{"role": "user", "content": request.query}],
                        reasoning_effort=cfg.resolve_reasoning_effort(m_id, request.preset),
                    )
                    _record_llm_step(llm_resp)
                    answer = llm_resp.text
                    yield format_sse_event(
                        "node_complete",
                        NodeCompleteEvent(
                            trace_id=trace_id,
                            hop=1,
                            node_id=current_tier,
                            latency_ms=llm_resp.latency_ms,
                            status="ok",
                        ),
                    )

            elif (
                pre.recommended_node == "crag_rag"
                or pre.domain == "rag_multihop"
                or (pre.domain == "multimodal_high_risk" and request.media is None and pre.margin < cfg.gate.min_router_margin)
            ):
                execution_path.append("crag_rag")
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="crag_rag",
                        provider="qdrant_local",
                        model=cfg.router.embedding_model,
                    ),
                )
                crag_result = await asyncio.to_thread(self.s.crag.retrieve_and_grade, request.query)
                crag_grade = crag_result.grade
                if crag_grade != "Incorrect":
                    grounding_context = crag_result.format_context()
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id="crag_rag",
                        latency_ms=crag_result.latency_ms,
                        status="ok" if crag_grade != "Incorrect" else "failed",
                        crag_grade=crag_grade,
                    ),
                )
                # Generate grounded draft with Tier 2 (or bandit tier)
                rag_tier = "tier_2_mid" if current_tier == "tier_1_small" else current_tier
                current_tier = rag_tier
                m_id = cfg.tier_routing[rag_tier]
                execution_path.append(rag_tier)
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=rag_tier,
                        provider=cfg.models[m_id].provider,
                        model=m_id,
                    ),
                )
                if crag_grade == "Incorrect":
                    rag_messages = [
                        {
                            "role": "system",
                            "content": (
                                "The knowledge base returned no relevant document for this question. If it asks "
                                "about a specific internal system, product, dataset or document, say that the "
                                "knowledge base has no information on it and do not guess any figures. Otherwise "
                                "give a direct, accurate, concise answer from general knowledge."
                            ),
                        },
                        {"role": "user", "content": request.query},
                    ]
                else:
                    rag_messages = [
                        {
                            "role": "system",
                            "content": "Answer strictly from the retrieved context below. Be concise and exact.",
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{crag_result.format_context()}\n\nQuestion: {request.query}",
                        },
                    ]
                llm_resp = await self.s.gateway.generate(
                    model_id=m_id,
                    messages=rag_messages,
                    reasoning_effort=cfg.resolve_reasoning_effort(m_id, request.preset),
                )
                _record_llm_step(llm_resp)
                answer = llm_resp.text
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=rag_tier,
                        latency_ms=llm_resp.latency_ms,
                        status="ok",
                    ),
                )

            else:
                # Direct LLM tier execution (Tier 1 / 2 / 3)
                if request.preset == "edge_low_latency" and pre.domain == "factual_qa":
                    current_tier = "tier_1_small"
                m_id = cfg.tier_routing[current_tier]
                execution_path.append(current_tier)
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=current_tier,
                        provider=cfg.models[m_id].provider,
                        model=m_id,
                    ),
                )
                llm_resp = await self.s.gateway.generate(
                    model_id=m_id,
                    messages=[
                        {"role": "system", "content": "Provide a direct, accurate, concise answer."},
                        {"role": "user", "content": request.query},
                    ],
                    reasoning_effort=cfg.resolve_reasoning_effort(m_id, request.preset),
                )
                _record_llm_step(llm_resp)
                answer = llm_resp.text
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=1,
                        node_id=current_tier,
                        latency_ms=llm_resp.latency_ms,
                        status="ok",
                    ),
                )

            # --- Multi-Signal Confidence Gate (Hop 1) ---
            gate_eval = self.s.gate.evaluate(
                hop=1,
                answer=answer,
                current_tier=current_tier,
                preset=request.preset,
                router_margin=pre.margin,
                router_confidence=pre.confidence,
                tool_exit_code=tool_exit_code,
                crag_grade=crag_grade,
                truncated=last_truncated,
                context=grounding_context,
                query=request.query,
            )
            yield format_sse_event(
                "gate_check",
                GateCheckEvent(
                    trace_id=trace_id,
                    hop=1,
                    passed=gate_eval.passed,
                    signals=gate_eval.signals,
                    escalate_to=gate_eval.escalate_to,
                ),
            )

            hop1_executed_tier = current_tier if current_tier in execution_path else None
            hop1_passed = gate_eval.passed

            # --- HOP 2: Bounded Escalation OR Cross-Model Verification ---
            if not gate_eval.passed and gate_eval.escalate_to and hop < cfg.service.max_hops:
                hop = 2
                esc_tier = gate_eval.escalate_to
                current_tier = esc_tier
                m_id = cfg.tier_routing[esc_tier]
                execution_path.append(esc_tier)
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=2,
                        node_id=esc_tier,
                        provider=cfg.models[m_id].provider,
                        model=m_id,
                    ),
                )
                ctx_msg = (
                    f"Context:\n{crag_result.format_context()}\n\n"
                    if (crag_result and crag_grade != "Incorrect")
                    else ""
                )
                llm_resp = await self.s.gateway.generate(
                    model_id=m_id,
                    messages=[
                        {"role": "system", "content": "Resolve carefully using all context and verify accuracy."},
                        {"role": "user", "content": f"{ctx_msg}Question: {request.query}\nPrevious draft: {answer}"},
                    ],
                    reasoning_effort=cfg.resolve_reasoning_effort(m_id, request.preset),
                )
                _record_llm_step(llm_resp)
                answer = llm_resp.text
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=2,
                        node_id=esc_tier,
                        latency_ms=llm_resp.latency_ms,
                        status="ok",
                    ),
                )
                gate_eval = self.s.gate.evaluate(
                    hop=2,
                    answer=answer,
                    current_tier=current_tier,
                    preset=request.preset,
                    router_margin=pre.margin,
                    router_confidence=pre.confidence,
                    tool_exit_code=tool_exit_code,
                    crag_grade=crag_grade,
                    truncated=last_truncated,
                    context=grounding_context,
                    query=request.query,
                )
                yield format_sse_event(
                    "gate_check",
                    GateCheckEvent(
                        trace_id=trace_id,
                        hop=2,
                        passed=gate_eval.passed,
                        signals=gate_eval.signals,
                        escalate_to=None,
                    ),
                )
            elif (
                hop < cfg.service.max_hops
                and (preset_cfg.enable_verifier or (pre.domain == "multimodal_high_risk" and request.preset != "edge_low_latency"))
                and winning_provider != "local_sandbox"
            ):
                hop = 2
                verifier_model = self.s.verifier.select_verifier_model(winning_provider)
                verifier_prov = cfg.models[verifier_model].provider
                execution_path.append("verifier")
                yield format_sse_event(
                    "node_start",
                    NodeStartEvent(
                        trace_id=trace_id,
                        hop=2,
                        node_id="verifier",
                        provider=verifier_prov,
                        model=verifier_model,
                    ),
                )
                ver_res = await self.s.verifier.verify(
                    query=request.query,
                    draft_answer=answer,
                    generator_provider=winning_provider,
                    context=crag_result.format_context() if crag_result else None,
                    preset=request.preset,
                )
                _record_verifier_step(ver_res)
                answer = ver_res.final_answer
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=2,
                        node_id="verifier",
                        latency_ms=ver_res.latency_ms,
                        status="ok" if ver_res.verdict != "REVISE" else "failed",
                    ),
                )
                gate_eval = self.s.gate.evaluate(
                    hop=2,
                    answer=answer,
                    current_tier=current_tier,
                    preset=request.preset,
                    router_margin=pre.margin,
                    router_confidence=pre.confidence,
                    tool_exit_code=tool_exit_code,
                    crag_grade=crag_grade,
                    truncated=last_truncated,
                    context=grounding_context,
                    query=request.query,
                    verifier_verdict=ver_res.verdict,
                )
                yield format_sse_event(
                    "gate_check",
                    GateCheckEvent(
                        trace_id=trace_id,
                        hop=2,
                        passed=gate_eval.passed,
                        signals=gate_eval.signals,
                        escalate_to=None,
                    ),
                )

        except ProviderGatewayError as exc:
            err_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            err_attempts = attempt_count + len(exc.attempts)
            self.s.telemetry.record_genai_span(
                span_name=f"dag.{current_tier}.error",
                app_trace_id=trace_id,
                model=winning_model,
                provider=winning_provider,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_ms=err_latency_ms,
                cost_usd=round(total_cost, 8),
                cache_hit=False,
                provider_failover=exc.failover_attempted or any_failover,
                error_message=exc.message,
                extra_attributes={
                    "neuroroute.preset": request.preset,
                    "neuroroute.domain": pre.domain,
                    "neuroroute.hops_used": hop,
                    "neuroroute.pre_router_ms": pre.pre_router_ms,
                    "neuroroute.error_code": exc.code,
                    "neuroroute.error_kind": exc.kind,
                    "neuroroute.attempt_count": max(1, err_attempts),
                },
            )
            yield format_sse_event(
                "error",
                ErrorEvent(
                    trace_id=trace_id,
                    code=exc.code,
                    message=exc.message,
                    failover_attempted=exc.failover_attempted,
                ),
            )
            return

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        total_cost = round(total_cost, 8)
        effective_attempts = max(1, attempt_count)
        served_by = _format_served_by(winning_provider, winning_model)
        rounded_tpm_wait = round(total_tpm_wait_ms, 3)
        rounded_queue_wait = round(total_queue_wait_ms, 3)
        rounded_retry_wait = round(total_retry_wait_ms, 3)
        rounded_service_ms = round(total_service_ms, 3)

        span_extra: dict[str, Any] = {
            "neuroroute.preset": request.preset,
            "neuroroute.domain": pre.domain,
            "neuroroute.hops_used": hop,
            "neuroroute.bandit_arm": selected_arm,
            "neuroroute.pre_router_ms": pre.pre_router_ms,
            "neuroroute.served_by": served_by,
            "neuroroute.cost_is_estimated": cost_is_estimated,
            "neuroroute.attempt_count": effective_attempts,
            "neuroroute.tpm_wait_ms": rounded_tpm_wait,
            "neuroroute.queue_wait_ms": rounded_queue_wait,
            "neuroroute.retry_wait_ms": rounded_retry_wait,
            "neuroroute.service_ms": rounded_service_ms,
            "gen_ai.response.finish_reason": last_finish_reason,
            "neuroroute.reasoning_tokens": total_reasoning_tokens,
            "neuroroute.reasoning_effort": last_reasoning_effort,
            "neuroroute.router_source": pre.router_source,
            "neuroroute.truncated": last_truncated,
        }
        if last_failover_reason:
            span_extra["neuroroute.failover_reason"] = last_failover_reason

        # Record OTel span + update online LinUCB bandit + store cache
        self.s.telemetry.record_genai_span(
            span_name=f"dag.{current_tier}",
            app_trace_id=trace_id,
            model=winning_model,
            provider=winning_provider,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_ms=total_latency_ms,
            cost_usd=total_cost,
            cache_hit=False,
            provider_failover=any_failover,
            extra_attributes=span_extra,
        )
        # Credit the arm only for its own decision: skip when another node answered (SymPy, multimodal, a
        # RAG/edge override), and reward the hop-1 answer of that arm, not an escalated model's rescue. The
        # cost is the full request cost, so an arm that needed escalation pays for it.
        if self.enable_bandit and hop1_executed_tier == selected_arm:
            quality_reward = 1.0 if hop1_passed else (0.55 if crag_grade == "Ambiguous" else 0.1)
            self.s.bandit.update(
                arm=selected_arm,
                features=selected_features,
                quality_reward=quality_reward,
                cost_usd=total_cost,
                preset=request.preset,
            )

        final_resp = InferResponse(
            trace_id=trace_id,
            answer=answer,
            served_by=served_by,
            failover_reason=last_failover_reason,
            preset=request.preset,
            cache_hit=False,
            hops_used=hop,
            execution_path=execution_path,
            provider_failover=any_failover,
            confidence_gate=gate_eval.confidence_gate,
            telemetry=TelemetryResult(
                gen_ai_request_model=winning_model,
                provider=winning_provider,
                served_by=served_by,
                failover_reason=last_failover_reason,
                provider_failover=any_failover,
                cost_is_estimated=cost_is_estimated,
                attempt_count=effective_attempts,
                tpm_wait_ms=rounded_tpm_wait,
                queue_wait_ms=rounded_queue_wait,
                retry_wait_ms=rounded_retry_wait,
                service_ms=rounded_service_ms,
                pre_router_ms=pre.pre_router_ms,
                total_latency_ms=total_latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                finish_reason=last_finish_reason,
                reasoning_tokens=total_reasoning_tokens,
                reasoning_effort=last_reasoning_effort,
                truncated=last_truncated,
            ),
        )
        # Never cache an answer that failed the gate or was truncated at any step.
        if self.enable_cache and gate_eval.passed and not any_truncated:
            await asyncio.to_thread(
                self.s.cache.store,
                query=request.query,
                category=pre.domain,
                preset=request.preset,
                response_payload=final_resp.model_dump(mode="json"),
                media_digest=media_digest,
            )

        for delta in _chunk_text(answer):
            yield format_sse_event("token_delta", TokenDeltaEvent(trace_id=trace_id, delta=delta))
        yield format_sse_event("final_result", final_resp)

    async def run_sync(self, request: InferRequest) -> InferResponse:
        """Execute DAG and return the final InferResponse JSON (used when stream=False)."""
        final_payload: str | None = None
        error_payload: str | None = None
        async for frame in self.run_stream(request):
            if frame.startswith("event: final_result\n"):
                final_payload = frame.split("\ndata: ", 1)[1].strip()
            elif frame.startswith("event: error\n"):
                error_payload = frame.split("\ndata: ", 1)[1].strip()
        if error_payload is not None:
            err = ErrorEvent.model_validate_json(error_payload)
            raise ProviderGatewayError(err.code, err.message, err.failover_attempted)
        if final_payload is None:
            raise RuntimeError("DAG stream terminated without final_result")
        return InferResponse.model_validate_json(final_payload)
