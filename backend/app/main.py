"""FastAPI application wiring lifespan, /v1/health, /v1/metrics, and /v1/infer (SSE + JSON)."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.app.config import AppConfig, get_config
from backend.app.dag.executor import DagExecutor, DagServices, build_dag_services
from backend.app.gateway.providers import ProviderGatewayError
from backend.app.schemas import InferRequest, InferResponse


def create_app(services: DagServices | None = None, config: AppConfig | None = None) -> FastAPI:
    """Create the FastAPI app with optional pre-built DagServices (for testing)."""
    cfg = config or get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_services = False
        if getattr(app.state, "services", None) is None:
            app.state.services = build_dag_services(cfg)
            cal_path = cfg.resolve_path(cfg.dataset.calibration_path)
            if cal_path.exists():
                app.state.services.pre_router.semantic.fit_calibration(cal_path)
            owns_services = True
        try:
            yield
        finally:
            if owns_services and getattr(app.state, "services", None) is not None:
                app.state.services.crag.close()

    app = FastAPI(
        title=cfg.service.name,
        version=cfg.service.version,
        lifespan=lifespan,
    )
    if services is not None:
        app.state.services = services

    raw_origins = os.getenv("CORS_ALLOW_ORIGINS", "*")
    allow_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/v1/health")
    async def health(request: Request) -> dict[str, Any]:
        svc: DagServices = request.app.state.services
        return {
            "status": "ok",
            "service": svc.config.service.name,
            "version": svc.config.service.version,
            "max_hops": svc.config.service.max_hops,
            "onnx_available": svc.pre_router.onnx.available,
            "providers": list(svc.config.providers.keys()),
            "qdrant_collection": svc.crag.collection_name,
        }

    @app.get("/v1/metrics")
    async def metrics(request: Request) -> dict[str, Any]:
        svc: DagServices = request.app.state.services
        db_path = svc.telemetry.db_path
        with sqlite3.connect(db_path, timeout=10.0) as conn:
            conn.row_factory = sqlite3.Row
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN json_extract(attributes_json, '$.cache_hit') = 1 THEN 1 ELSE 0 END), 0) AS cache_hits,
                    COALESCE(SUM(CASE WHEN json_extract(attributes_json, '$.provider_failover') = 1 THEN 1 ELSE 0 END), 0) AS failovers,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(CAST(json_extract(attributes_json, '$."neuroroute.pre_router_ms"') AS REAL)), 0.0) AS avg_pre_router_ms,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS total_output_tokens
                FROM otel_spans
                """
            ).fetchone()
            domain_rows = conn.execute(
                """
                SELECT
                    COALESCE(json_extract(attributes_json, '$."neuroroute.domain"'), 'cached_or_other') AS domain,
                    COUNT(*) AS cnt
                FROM otel_spans
                GROUP BY domain
                ORDER BY cnt DESC
                """
            ).fetchall()

        total_in = int(agg["total_input_tokens"])
        total_out = int(agg["total_output_tokens"])
        total_cost = round(float(agg["total_cost_usd"]), 8)
        frontier_model_id = svc.config.tier_routing["tier_3_frontier"]
        frontier_baseline_cost = svc.config.models[frontier_model_id].compute_cost_usd(total_in, total_out)
        cost_savings_usd = round(max(0.0, frontier_baseline_cost - total_cost), 8)
        cost_savings_pct = (
            round(((frontier_baseline_cost - total_cost) / frontier_baseline_cost) * 100.0, 2)
            if frontier_baseline_cost > 0.0
            else 0.0
        )

        return {
            "total_requests": int(agg["total_requests"]),
            "cache_hits": int(agg["cache_hits"]),
            "failovers": int(agg["failovers"]),
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 3),
            "avg_pre_router_ms": round(float(agg["avg_pre_router_ms"]), 3),
            "total_cost_usd": total_cost,
            "frontier_baseline_cost_usd": frontier_baseline_cost,
            "frontier_baseline_model": frontier_model_id,
            "cost_savings_usd": cost_savings_usd,
            "cost_savings_pct": cost_savings_pct,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "providers": list(svc.config.providers.keys()),
            "domain_distribution": {str(r["domain"]): int(r["cnt"]) for r in domain_rows},
            "bandit_arms": svc.bandit.get_stats(),
            "recent_spans": svc.telemetry.fetch_spans(limit=25),
        }

    @app.post("/v1/infer", response_model=None)
    async def infer(payload: InferRequest, request: Request) -> StreamingResponse | InferResponse:
        svc: DagServices = request.app.state.services
        executor = DagExecutor(svc)
        if payload.stream:
            return StreamingResponse(
                executor.run_stream(payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        try:
            return await executor.run_sync(payload)
        except ProviderGatewayError as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": exc.code,
                    "message": exc.message,
                    "failover_attempted": exc.failover_attempted,
                },
            ) from exc

    return app


app = create_app()
