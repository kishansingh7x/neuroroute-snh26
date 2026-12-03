"""Bounded max_hops=2 6-component DAG orchestrator with live SSE streaming."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from backend.app.config import AppConfig, get_config
from backend.app.dag.crag import CragResult, HybridCragRetriever
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.math_tool import evaluate_math_query
from backend.app.dag.multimodal import MultimodalHandler
from backend.app.dag.verifier import CrossModelVerifier
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway, ProviderGatewayError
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


def build_dag_services(config: AppConfig | None = None) -> DagServices:
    """Construct shared runtime services using backend/config.json paths."""
    cfg = config or get_config()
    gateway = ProviderGateway(config=cfg)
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


class DagExecutor:
    """Executes the 6-component DAG with bounded max_hops=2 and live SSE events."""

    def __init__(self, services: DagServices) -> None:
        self.s = services

    async def run_stream(self, request: InferRequest) -> AsyncIterator[str]:
        """Yield formatted SSE events ending with final_result or error."""
        trace_id = str(uuid.uuid4())
        t_start = time.perf_counter()
        cfg = self.s.config
        preset_cfg = cfg.presets[request.preset]
        media_digest = (
            hashlib.sha256(request.media.data_base64.encode("utf-8")).hexdigest()
            if request.media is not None
            else None
        )

        # 1. Zero-LLM Pre-Router (<15 ms)
        pre = self.s.pre_router.route(request.query, request.media)

        # 2. Prompt-hash & category-aware semantic cache lookup
        cached = self.s.cache.lookup(
            query=request.query,
            category=pre.domain,
            preset=request.preset,
            media_digest=media_digest,
        )
        if cached is not None:
            cached_resp = InferResponse.model_validate(
                {
                    **cached.payload,
                    "trace_id": trace_id,
                    "cache_hit": True,
                    "hops_used": 0,
                    "telemetry": {
                        **cached.payload["telemetry"],
                        "pre_router_ms": pre.pre_router_ms,
                        "total_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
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
                },
            )
            for delta in _chunk_text(cached_resp.answer):
                yield format_sse_event("token_delta", TokenDeltaEvent(trace_id=trace_id, delta=delta))
            yield format_sse_event("final_result", cached_resp)
            return

        # 3. Contextual Bandit arm selection
        requires_rag_or_risk = pre.domain in ("rag_multihop", "multimodal_high_risk")
        bandit_sel = self.s.bandit.select_arm(
            complexity_score=pre.complexity_score,
            router_confidence=pre.confidence,
            router_margin=pre.margin,
            preset=request.preset,
            requires_rag_or_high_risk=requires_rag_or_risk,
        )
        yield format_sse_event(
            "route_decision",
            RouteDecisionEvent(
                trace_id=trace_id,
                pre_router_ms=pre.pre_router_ms,
                router_source=pre.router_source,
                complexity_score=pre.complexity_score,
                bandit_arm=bandit_sel.arm,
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
        winning_model = cfg.tier_routing.get(bandit_sel.arm, cfg.tier_routing["tier_1_small"])
        winning_provider = cfg.models[winning_model].provider
        tool_exit_code: int | None = None
        crag_grade: CragGrade | None = None
        crag_result: CragResult | None = None
        answer = ""
        current_tier = bandit_sel.arm
        hop = 1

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
                math_res = evaluate_math_query(request.query)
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
                final_resp = InferResponse(
                    trace_id=trace_id,
                    answer="Request rejected by deterministic security sandbox (unsafe expression).",
                    preset=request.preset,
                    cache_hit=False,
                    hops_used=1,
                    execution_path=execution_path,
                    provider_failover=False,
                    confidence_gate=gate_eval.confidence_gate,
                    telemetry=TelemetryResult(
                        gen_ai_request_model="sympy_ast",
                        provider="local_sandbox",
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
                total_in += mm_res.input_tokens
                total_out += mm_res.output_tokens
                total_cost += mm_res.cost_usd
                any_failover = any_failover or mm_res.provider_failover
                winning_model = mm_res.model
                winning_provider = mm_res.provider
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
                    )
                    total_in += llm_resp.input_tokens
                    total_out += llm_resp.output_tokens
                    total_cost += llm_resp.cost_usd
                    any_failover = any_failover or llm_resp.provider_failover
                    winning_model = llm_resp.model
                    winning_provider = llm_resp.provider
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
                math_res = evaluate_math_query(request.query)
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
                else:
                    # Unparsed word problem -> fall back cleanly to LLM tier on Hop 1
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
                    )
                    total_in += llm_resp.input_tokens
                    total_out += llm_resp.output_tokens
                    total_cost += llm_resp.cost_usd
                    any_failover = any_failover or llm_resp.provider_failover
                    winning_model = llm_resp.model
                    winning_provider = llm_resp.provider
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
                crag_result = self.s.crag.retrieve_and_grade(request.query)
                crag_grade = crag_result.grade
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
                llm_resp = await self.s.gateway.generate(
                    model_id=m_id,
                    messages=[
                        {
                            "role": "system",
                            "content": "Answer strictly from the retrieved context below. Be concise and exact.",
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{crag_result.format_context()}\n\nQuestion: {request.query}",
                        },
                    ],
                )
                total_in += llm_resp.input_tokens
                total_out += llm_resp.output_tokens
                total_cost += llm_resp.cost_usd
                any_failover = any_failover or llm_resp.provider_failover
                winning_model = llm_resp.model
                winning_provider = llm_resp.provider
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
                )
                total_in += llm_resp.input_tokens
                total_out += llm_resp.output_tokens
                total_cost += llm_resp.cost_usd
                any_failover = any_failover or llm_resp.provider_failover
                winning_model = llm_resp.model
                winning_provider = llm_resp.provider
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
                tool_exit_code=tool_exit_code,
                crag_grade=crag_grade,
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
                ctx_msg = f"Context:\n{crag_result.format_context()}\n\n" if crag_result else ""
                llm_resp = await self.s.gateway.generate(
                    model_id=m_id,
                    messages=[
                        {"role": "system", "content": "Resolve carefully using all context and verify accuracy."},
                        {"role": "user", "content": f"{ctx_msg}Question: {request.query}\nPrevious draft: {answer}"},
                    ],
                )
                total_in += llm_resp.input_tokens
                total_out += llm_resp.output_tokens
                total_cost += llm_resp.cost_usd
                any_failover = any_failover or llm_resp.provider_failover
                winning_model = llm_resp.model
                winning_provider = llm_resp.provider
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
                    tool_exit_code=tool_exit_code,
                    crag_grade=crag_grade,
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
                )
                total_in += ver_res.input_tokens
                total_out += ver_res.output_tokens
                total_cost += ver_res.cost_usd
                any_failover = any_failover or ver_res.provider_failover
                answer = ver_res.final_answer
                yield format_sse_event(
                    "node_complete",
                    NodeCompleteEvent(
                        trace_id=trace_id,
                        hop=2,
                        node_id="verifier",
                        latency_ms=ver_res.latency_ms,
                        status="ok",
                    ),
                )
                gate_eval = self.s.gate.evaluate(
                    hop=2,
                    answer=answer,
                    current_tier=current_tier,
                    preset=request.preset,
                    router_margin=pre.margin,
                    tool_exit_code=tool_exit_code,
                    crag_grade=crag_grade,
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
            extra_attributes={
                "neuroroute.preset": request.preset,
                "neuroroute.domain": pre.domain,
                "neuroroute.hops_used": hop,
                "neuroroute.bandit_arm": bandit_sel.arm,
                "neuroroute.pre_router_ms": pre.pre_router_ms,
            },
        )
        quality_reward = 1.0 if gate_eval.passed else (0.55 if crag_grade == "Ambiguous" else 0.1)
        self.s.bandit.update(
            arm=bandit_sel.arm,
            features=bandit_sel.features,
            quality_reward=quality_reward,
            cost_usd=total_cost,
            preset=request.preset,
        )

        final_resp = InferResponse(
            trace_id=trace_id,
            answer=answer,
            preset=request.preset,
            cache_hit=False,
            hops_used=hop,
            execution_path=execution_path,
            provider_failover=any_failover,
            confidence_gate=gate_eval.confidence_gate,
            telemetry=TelemetryResult(
                gen_ai_request_model=winning_model,
                provider=winning_provider,
                pre_router_ms=pre.pre_router_ms,
                total_latency_ms=total_latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
            ),
        )
        if gate_eval.passed:
            self.s.cache.store(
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
