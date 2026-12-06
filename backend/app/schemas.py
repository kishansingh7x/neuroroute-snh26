"""Pydantic v2 request, response, and SSE event schemas matching docs/Architecture.md."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator


PresetType = Literal["edge_low_latency", "balanced", "high_assurance"]
MimeType = Literal["image/png", "image/jpeg", "audio/wav", "audio/mpeg"]
RouterSource = Literal["onnx", "semantic", "guard"]
CragGrade = Literal["Correct", "Incorrect", "Ambiguous"]


class MediaAttachment(BaseModel):
    mime_type: MimeType
    data_base64: str = Field(min_length=1)


class InferRequest(BaseModel):
    query: str = Field(min_length=1)
    preset: PresetType = "balanced"
    media: MediaAttachment | None = None
    stream: bool = True
    session_id: str | None = None

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must be a non-empty string")
        return stripped


class ConfidenceGateResult(BaseModel):
    passed: bool
    tool_exit_code: int | None = None
    schema_valid: bool
    crag_grade: CragGrade | None = None
    router_margin: float
    # True/False when a retrieved context exists and the answer states numbers; None = not applicable.
    grounded: bool | None = None
    # Cross-model verifier verdict on hop 2: PASS, REVISE or UNPARSED (no usable verdict); None = not run.
    verifier_verdict: str | None = None


class TelemetryResult(BaseModel):
    gen_ai_request_model: str
    provider: str
    served_by: str | None = None
    failover_reason: str | None = None
    provider_failover: bool = False
    cost_is_estimated: bool = False
    attempt_count: int = Field(default=1, ge=1)
    tpm_wait_ms: float = Field(default=0.0, ge=0.0)
    queue_wait_ms: float = Field(default=0.0, ge=0.0)
    retry_wait_ms: float = Field(default=0.0, ge=0.0)
    service_ms: float = Field(default=0.0, ge=0.0)
    pre_router_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    finish_reason: str | None = None
    reasoning_tokens: int = Field(default=0, ge=0)
    reasoning_effort: str | None = None
    truncated: bool = False


class InferResponse(BaseModel):
    trace_id: str
    answer: str
    served_by: str | None = None
    failover_reason: str | None = None
    preset: PresetType
    cache_hit: bool
    hops_used: int = Field(ge=0, le=2)
    execution_path: list[str]
    provider_failover: bool
    confidence_gate: ConfidenceGateResult
    telemetry: TelemetryResult


# --- SSE Event Payloads ---


class RouteDecisionEvent(BaseModel):
    trace_id: str
    pre_router_ms: float = Field(ge=0.0)
    router_source: RouterSource
    complexity_score: float = Field(ge=0.0, le=1.0)
    bandit_arm: str
    preset: PresetType
    domain: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    margin: float | None = Field(default=None, ge=0.0, le=1.0)


class NodeStartEvent(BaseModel):
    trace_id: str
    hop: int = Field(ge=1, le=2)
    node_id: str
    provider: str
    model: str


class NodeCompleteEvent(BaseModel):
    trace_id: str
    hop: int = Field(ge=1, le=2)
    node_id: str
    latency_ms: float = Field(ge=0.0)
    status: Literal["ok", "failed", "skipped"]
    crag_grade: CragGrade | None = None
    tool_exit_code: int | None = None


class GateSignals(BaseModel):
    schema_valid: bool
    tool_ok: bool
    crag_grade: CragGrade | None = None
    margin: float
    grounded: bool | None = None
    verifier_verdict: str | None = None


class GateCheckEvent(BaseModel):
    trace_id: str
    hop: int = Field(ge=1, le=2)
    passed: bool
    signals: GateSignals
    escalate_to: str | None = None


class TokenDeltaEvent(BaseModel):
    trace_id: str
    delta: str


class ErrorEvent(BaseModel):
    trace_id: str
    code: str
    message: str
    failover_attempted: bool


def format_sse_event(event_name: str, payload: BaseModel) -> str:
    """Serialize an SSE event frame compliant with text/event-stream."""
    return f"event: {event_name}\ndata: {json.dumps(payload.model_dump(mode='json'))}\n\n"
