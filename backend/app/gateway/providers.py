"""Async Groq Cloud + Google AI Studio gateway with automatic cross-provider failover."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass

import httpx

from backend.app.config import AppConfig, ModelConfig, ProviderConfig, get_config
from backend.app.schemas import MediaAttachment


class ProviderGatewayError(RuntimeError):
    """Raised when both primary and failover providers fail."""

    def __init__(self, code: str, message: str, failover_attempted: bool) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.failover_attempted = failover_attempted


@dataclass(slots=True)
class ProviderResponse:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    provider_failover: bool = False
    failover_reason: str | None = None


class ProviderGateway:
    """Resilient multi-provider LLM & multimodal gateway driven solely by backend/config.json."""

    def __init__(
        self,
        config: AppConfig | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or get_config()
        self._external_client = client

    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        media: MediaAttachment | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        """Execute inference on model_id, failing over cross-provider if configured."""
        if model_id not in self.config.models:
            raise ProviderGatewayError("UNKNOWN_MODEL", f"Unknown model_id: {model_id}", False)

        primary_cfg = self.config.models[model_id]
        try:
            return await self._invoke_single(
                model_id=model_id,
                model_cfg=primary_cfg,
                messages=messages,
                media=media,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as primary_exc:
            failover_id = primary_cfg.failover_model
            if not failover_id or failover_id not in self.config.models:
                raise ProviderGatewayError(
                    "PROVIDER_FAILED",
                    f"Primary model {model_id} failed: {primary_exc}",
                    failover_attempted=False,
                ) from primary_exc

            failover_cfg = self.config.models[failover_id]
            try:
                resp = await self._invoke_single(
                    model_id=failover_id,
                    model_cfg=failover_cfg,
                    messages=messages,
                    media=media,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                resp.provider_failover = True
                resp.failover_reason = f"{primary_cfg.provider}/{model_id}: {primary_exc}"
                return resp
            except Exception as failover_exc:
                raise ProviderGatewayError(
                    "ALL_PROVIDERS_FAILED",
                    f"Primary ({model_id}: {primary_exc}) and failover ({failover_id}: {failover_exc}) failed",
                    failover_attempted=True,
                ) from failover_exc

    async def _invoke_single(
        self,
        model_id: str,
        model_cfg: ModelConfig,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float,
        max_tokens: int,
    ) -> ProviderResponse:
        provider_cfg = self.config.providers[model_cfg.provider]
        api_key = provider_cfg.resolve_api_key()
        if not api_key:
            raise RuntimeError(f"Missing API key in env var {provider_cfg.api_key_env}")

        timeout = min(model_cfg.timeout_seconds, provider_cfg.timeout_seconds)
        t0 = time.perf_counter()

        if self._external_client is not None:
            client = self._external_client
            owns_client = False
        else:
            client = httpx.AsyncClient(timeout=timeout)
            owns_client = True

        try:
            if model_cfg.provider == "groq":
                if model_cfg.role == "audio_transcription":
                    text, in_tok, out_tok = await self._call_groq_whisper(
                        client, provider_cfg, api_key, model_id, media, timeout
                    )
                else:
                    text, in_tok, out_tok = await self._call_groq_chat(
                        client, provider_cfg, api_key, model_id, messages, temperature, max_tokens, timeout
                    )
            elif model_cfg.provider == "google_ai_studio":
                text, in_tok, out_tok = await self._call_gemini(
                    client, provider_cfg, api_key, model_id, messages, media, temperature, max_tokens, timeout
                )
            else:
                raise RuntimeError(f"Unsupported provider {model_cfg.provider!r}")
        finally:
            if owns_client:
                await client.aclose()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        cost_usd = model_cfg.compute_cost_usd(in_tok, out_tok)
        return ProviderResponse(
            text=text,
            model=model_id,
            provider=model_cfg.provider,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    async def _call_groq_chat(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout: float,
    ) -> tuple[str, int, int]:
        url = f"{provider_cfg.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = await client.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    async def _call_groq_whisper(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        media: MediaAttachment | None,
        timeout: float,
    ) -> tuple[str, int, int]:
        if media is None or not media.mime_type.startswith("audio/"):
            raise RuntimeError("Whisper transcription requires an audio/* attachment")
        url = f"{provider_cfg.base_url.rstrip('/')}/audio/transcriptions"
        ext = "wav" if media.mime_type == "audio/wav" else "mp3"
        raw_bytes = base64.b64decode(media.data_base64)
        headers = {"Authorization": f"Bearer {api_key}"}
        files = {"file": (f"audio.{ext}", raw_bytes, media.mime_type)}
        data = {"model": model_id}
        resp = await client.post(url, headers=headers, files=files, data=data, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        transcript = body.get("text", "")
        approx_in = max(1, len(raw_bytes) // 320)
        approx_out = max(1, len(transcript.split()))
        return transcript, approx_in, approx_out

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float,
        max_tokens: int,
        timeout: float,
    ) -> tuple[str, int, int]:
        url = f"{provider_cfg.base_url.rstrip('/')}/models/{model_id}:generateContent"
        parts: list[dict] = []
        prompt_text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        parts.append({"text": prompt_text})
        if media is not None:
            parts.append({"inline_data": {"mime_type": media.mime_type, "data": media.data_base64}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        resp = await client.post(url, params={"key": api_key}, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini response contained no candidates")
        out_parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in out_parts)
        usage = data.get("usageMetadata", {})
        return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0))
