"""Multimodal handler: Groq whisper-large-v3-turbo (audio) + Google AI Studio vision with NVIDIA NIM failover."""

from __future__ import annotations

from dataclasses import dataclass

from backend.app.config import AppConfig, get_config
from backend.app.gateway.providers import ProviderGateway
from backend.app.schemas import MediaAttachment


TRANSCRIBE_INSTRUCTION = (
    "Transcribe the attached audio verbatim. Output only the transcript text, with no commentary and no answer."
)


@dataclass(slots=True)
class MultimodalResult:
    modality: str  # "audio" | "vision"
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    provider_failover: bool
    failover_reason: str | None = None
    cost_is_estimated: bool = False
    attempt_count: int = 1
    queue_wait_ms: float = 0.0
    retry_wait_ms: float = 0.0
    service_ms: float = 0.0


class MultimodalHandler:
    """Dispatches audio/image payloads to config-driven provider models with automatic failover."""

    def __init__(self, gateway: ProviderGateway, config: AppConfig | None = None) -> None:
        self.gateway = gateway
        self.config = config or get_config()

    async def process(self, query: str, media: MediaAttachment) -> MultimodalResult:
        if media.mime_type.startswith("audio/"):
            audio_model = self.config.tier_routing["audio"]
            # Whisper ignores chat messages, but a failover model (Gemini) reads them: ask it to transcribe,
            # never to answer, so the next step always receives a transcript and not an unverified answer.
            resp = await self.gateway.generate(
                model_id=audio_model,
                messages=[{"role": "user", "content": TRANSCRIBE_INSTRUCTION}],
                media=media,
            )
            return MultimodalResult(
                modality="audio",
                text=resp.text,
                model=resp.model,
                provider=resp.provider,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                latency_ms=resp.latency_ms,
                cost_usd=resp.cost_usd,
                provider_failover=resp.provider_failover,
                failover_reason=resp.failover_reason,
                cost_is_estimated=resp.cost_is_estimated,
                attempt_count=max(1, len(resp.attempts)),
                queue_wait_ms=resp.queue_wait_ms,
                retry_wait_ms=resp.retry_wait_ms,
                service_ms=resp.service_ms,
            )

        vision_model = self.config.tier_routing["vision"]
        resp = await self.gateway.generate(
            model_id=vision_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precision visual inspection assistant. Report exact observed details concisely.",
                },
                {"role": "user", "content": query},
            ],
            media=media,
        )
        return MultimodalResult(
            modality="vision",
            text=resp.text,
            model=resp.model,
            provider=resp.provider,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            cost_usd=resp.cost_usd,
            provider_failover=resp.provider_failover,
            failover_reason=resp.failover_reason,
            cost_is_estimated=resp.cost_is_estimated,
            attempt_count=max(1, len(resp.attempts)),
            queue_wait_ms=resp.queue_wait_ms,
            retry_wait_ms=resp.retry_wait_ms,
            service_ms=resp.service_ms,
        )
