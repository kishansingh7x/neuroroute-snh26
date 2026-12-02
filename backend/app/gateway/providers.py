"""Async 3-provider gateway (Groq + Google AI Studio + NVIDIA NIM) with TPM pacer and failover."""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Awaitable, Callable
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
    tpm_wait_ms: float = 0.0


class TokenBucketLimiter:
    """Async token-bucket TPM pacer so batch runs respect provider token-per-minute limits."""

    def __init__(
        self,
        tpm_limit: int,
        burst_tokens: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.tpm_limit = tpm_limit
        self.capacity = float(burst_tokens or tpm_limit)
        self.rate_per_sec = tpm_limit / 60.0
        self.tokens = self.capacity
        self._clock = clock
        self._sleep = sleep_fn
        self._last_refill = clock()
        self._lock = asyncio.Lock()
        self.total_waited_ms = 0.0
        self.total_consumed = 0

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
            self._last_refill = now

    async def acquire(self, estimated_tokens: int) -> float:
        """Reserve estimated_tokens from bucket, sleeping if virtual debt is incurred."""
        needed = float(min(max(1, estimated_tokens), self.capacity))
        wait_sec = 0.0
        async with self._lock:
            self._refill()
            self.tokens -= needed
            self.total_consumed += int(needed)
            if self.tokens < 0.0:
                wait_sec = (-self.tokens) / self.rate_per_sec
        if wait_sec > 0.0:
            await self._sleep(wait_sec)
            wait_ms = round(wait_sec * 1000.0, 3)
            self.total_waited_ms += wait_ms
            return wait_ms
        return 0.0

    def reconcile(self, estimated_tokens: int, actual_tokens: int) -> None:
        """Adjust token bucket after actual token usage is reported."""
        delta = estimated_tokens - max(0, actual_tokens)
        self.tokens = min(self.capacity, self.tokens + delta)


def _is_rate_limit_or_timeout(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429
    return False


def _estimate_request_tokens(
    messages: list[dict[str, str]],
    media: MediaAttachment | None,
    max_tokens: int,
) -> int:
    chars = sum(len(m.get("content", "")) for m in messages)
    media_est = (len(media.data_base64) // 320) if media is not None else 0
    return max(16, (chars // 4) + media_est + min(max_tokens, 512))


class ProviderGateway:
    """Resilient 3-provider LLM & multimodal gateway driven solely by backend/config.json."""

    def __init__(
        self,
        config: AppConfig | None = None,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config or get_config()
        self._external_client = client
        self.limiters: dict[str, TokenBucketLimiter] = {}
        for name, prov in self.config.providers.items():
            if prov.tpm_enabled and prov.tpm_limit:
                self.limiters[name] = TokenBucketLimiter(
                    tpm_limit=prov.tpm_limit,
                    burst_tokens=prov.tpm_burst,
                    clock=clock,
                    sleep_fn=sleep_fn,
                )

    def _ordered_failovers(
        self,
        primary_cfg: ModelConfig,
        exc: Exception,
        media: MediaAttachment | None,
    ) -> list[str]:
        """Select ordered cross-provider failover models; 429/timeout prioritizes NVIDIA NIM."""
        prefer_rate_limit = _is_rate_limit_or_timeout(exc) or (
            media is not None
            and media.mime_type.startswith("image/")
            and primary_cfg.provider == "google_ai_studio"
        )
        raw_candidates = (
            [primary_cfg.rate_limit_failover_model, primary_cfg.failover_model]
            if prefer_rate_limit
            else [primary_cfg.failover_model, primary_cfg.rate_limit_failover_model]
        )
        seen: set[str] = set()
        ordered: list[str] = []
        for cand in raw_candidates:
            if cand and cand in self.config.models and cand not in seen:
                seen.add(cand)
                ordered.append(cand)
        return ordered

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
            candidates = self._ordered_failovers(primary_cfg, primary_exc, media)
            if not candidates:
                raise ProviderGatewayError(
                    "PROVIDER_FAILED",
                    f"Primary model {model_id} failed: {primary_exc}",
                    failover_attempted=False,
                ) from primary_exc

            errors: list[str] = []
            attempted_any = False
            for failover_id in candidates:
                failover_cfg = self.config.models[failover_id]
                prov_cfg = self.config.providers[failover_cfg.provider]
                # Skip unconfigured optional fallback providers if another candidate exists
                if not prov_cfg.resolve_api_key() and len(candidates) > 1:
                    errors.append(f"{failover_id}: missing {prov_cfg.api_key_env}")
                    continue
                attempted_any = True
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
                    errors.append(f"{failover_id}: {failover_exc}")

            raise ProviderGatewayError(
                "ALL_PROVIDERS_FAILED",
                f"Primary ({model_id}: {primary_exc}) and failover ({'; '.join(errors)}) failed",
                failover_attempted=attempted_any,
            ) from primary_exc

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

        limiter = self.limiters.get(model_cfg.provider)
        est_tokens = _estimate_request_tokens(messages, media, max_tokens)
        wait_ms = await limiter.acquire(est_tokens) if limiter is not None else 0.0

        timeout = min(model_cfg.timeout_seconds, provider_cfg.timeout_seconds)
        t0 = time.perf_counter()

        if self._external_client is not None:
            client = self._external_client
            owns_client = False
        else:
            client = httpx.AsyncClient(timeout=timeout)
            owns_client = True

        try:
            if model_cfg.provider in ("groq", "nvidia_nim"):
                if model_cfg.role == "audio_transcription":
                    text, in_tok, out_tok = await self._call_groq_whisper(
                        client, provider_cfg, api_key, model_id, media, timeout
                    )
                else:
                    text, in_tok, out_tok = await self._call_openai_chat(
                        client,
                        provider_cfg,
                        api_key,
                        model_id,
                        messages,
                        media if model_cfg.provider == "nvidia_nim" else None,
                        temperature,
                        max_tokens,
                        timeout,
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

        if limiter is not None:
            limiter.reconcile(est_tokens, in_tok + out_tok)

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
            tpm_wait_ms=wait_ms,
        )

    async def _call_openai_chat(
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
        url = f"{provider_cfg.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        wire_messages: list[dict[str, object]] = []
        for idx, msg in enumerate(messages):
            if media is not None and media.mime_type.startswith("image/") and idx == len(messages) - 1:
                wire_messages.append(
                    {
                        "role": msg.get("role", "user"),
                        "content": [
                            {"type": "text", "text": msg.get("content", "")},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media.mime_type};base64,{media.data_base64}"},
                            },
                        ],
                    }
                )
            else:
                wire_messages.append(dict(msg))

        payload = {
            "model": model_id,
            "messages": wire_messages,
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
