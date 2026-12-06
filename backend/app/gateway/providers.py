"""Async 3-provider gateway (Groq + Google AI Studio + NVIDIA NIM) with secret redaction,
bounded retry, typed error classification, truncation recovery, attempt accounting, and TPM pacer."""

from __future__ import annotations

import asyncio
import base64
import io
import math
import random
import re
import struct
import time
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from backend.app.config import AppConfig, ModelConfig, ProviderConfig, get_config
from backend.app.schemas import MediaAttachment

ErrorKind = Literal["rate_limit", "server", "timeout", "auth", "config", "parse"]
FAILOVER_KINDS: frozenset[ErrorKind] = frozenset({"rate_limit", "server", "timeout"})

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([?&](?:api_)?key=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"([?&]token=)[^&\s\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+"), r"\1[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"\bgsk_[0-9A-Za-z_\-]{20,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\bnvapi-[0-9A-Za-z_\-]{20,}"), "[REDACTED_NVIDIA_KEY]"),
)


def redact(text: str) -> str:
    """Scrub API keys, bearer tokens, and provider secret prefixes from any string."""
    if not text:
        return ""
    scrubbed = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


class ProviderError(RuntimeError):
    """Typed, secret-scrubbed provider call error."""

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        self.kind: ErrorKind = kind
        self.status = status
        self.retry_after = retry_after
        self.message = redact(message)
        super().__init__(self.message)


class ProviderGatewayError(RuntimeError):
    """Raised when primary and eligible failover providers fail."""

    def __init__(
        self,
        code: str,
        message: str,
        failover_attempted: bool = False,
        *,
        kind: ErrorKind = "server",
        status_code: int | None = None,
        attempts: list["Attempt"] | None = None,
    ) -> None:
        self.code = code
        self.message = redact(message)
        self.failover_attempted = failover_attempted
        self.kind: ErrorKind = kind
        self.status_code = status_code
        self.attempts: list[Attempt] = attempts or []
        super().__init__(self.message)


@dataclass(slots=True)
class Attempt:
    provider: str
    model: str
    ok: bool
    error_kind: ErrorKind | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    queue_wait_ms: float = 0.0
    retry_wait_ms: float = 0.0
    service_ms: float = 0.0
    cost_usd: float = 0.0
    truncated: bool = False
    breaker_open: bool = False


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
    queue_wait_ms: float = 0.0
    retry_wait_ms: float = 0.0
    service_ms: float = 0.0
    finish_reason: str | None = None
    reasoning_tokens: int = 0
    reasoning_effort: str | None = None
    truncated: bool = False
    cost_is_estimated: bool = False
    attempts: list[Attempt] = field(default_factory=list)


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def classify(exc: BaseException) -> ProviderError:
    """Map low-level network/HTTP/validation exceptions into typed ProviderError without leaking URLs/keys."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError)):
        return ProviderError("timeout", f"Upstream request timed out ({type(exc).__name__})")
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code if exc.response is not None else 500
        host = redact(exc.request.url.host if exc.request and exc.request.url else "unknown-host")
        retry_after = _parse_retry_after(exc.response.headers.get("retry-after") if exc.response else None)
        if status == 429:
            return ProviderError(
                "rate_limit",
                f"HTTP 429 rate_limit from {host}",
                status=status,
                retry_after=retry_after,
            )
        if status in (401, 403):
            return ProviderError("auth", f"HTTP {status} auth error from {host}", status=status)
        if status >= 500:
            return ProviderError(
                "server",
                f"HTTP {status} upstream server error from {host}",
                status=status,
                retry_after=retry_after,
            )
        return ProviderError("config", f"HTTP {status} client/config error from {host}", status=status)
    if isinstance(exc, httpx.RequestError):
        host = redact(exc.request.url.host if exc.request and exc.request.url else "unknown-host")
        return ProviderError("server", f"Transport error communicating with {host}: {type(exc).__name__}")
    if isinstance(exc, ValueError):
        return ProviderError("config", redact(str(exc)))
    return ProviderError("parse", f"Malformed upstream response: {redact(str(exc))}")


class TokenBucketLimiter:
    """Async dual TPM + RPM pacer with header synchronization so batch runs respect provider limits."""

    def __init__(
        self,
        tpm_limit: int,
        burst_tokens: int | None = None,
        rpm_limit: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.tpm_limit = tpm_limit
        self.rpm_limit = rpm_limit
        self.capacity = float(burst_tokens or tpm_limit)
        self.rate_per_sec = tpm_limit / 60.0
        self.tokens = self.capacity
        self._min_interval_sec = (60.0 / rpm_limit) if (rpm_limit and rpm_limit > 0) else 0.0
        self._clock = clock
        self._sleep = sleep_fn
        self._last_refill = clock()
        self._last_dispatch = 0.0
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
        """Reserve estimated_tokens and an RPM slot, sleeping if virtual debt is incurred."""
        needed = float(min(max(1, estimated_tokens), self.capacity))
        wait_sec = 0.0
        async with self._lock:
            now = self._clock()
            self._refill()
            self.tokens -= needed
            self.total_consumed += int(needed)
            token_wait = (-self.tokens) / self.rate_per_sec if self.tokens < 0.0 else 0.0
            rpm_wait = (
                max(0.0, (self._last_dispatch + self._min_interval_sec) - now)
                if (self._min_interval_sec > 0.0 and self._last_dispatch > 0.0)
                else 0.0
            )
            wait_sec = max(token_wait, rpm_wait)
            self._last_dispatch = now + wait_sec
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

    def sync_remaining(self, remaining_tokens: int | None) -> None:
        """Align local token headroom with upstream x-ratelimit-remaining-tokens header."""
        if remaining_tokens is None or remaining_tokens < 0:
            return
        self._refill()
        self.tokens = min(self.tokens, float(remaining_tokens))


def _estimate_request_tokens(
    messages: list[dict[str, Any]],
    media: MediaAttachment | None,
    max_tokens: int,
    has_reasoning: bool = False,
) -> int:
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    media_est = (len(media.data_base64) // 320) if media is not None else 0
    # Groq reserves the full requested completion budget against TPM when the request is admitted, so the
    # limiter must too (it is reconciled to actual usage afterwards). has_reasoning is kept for callers.
    out_budget = max_tokens
    return max(16, (chars // 4) + media_est + out_budget)


class ProviderGateway:
    """Resilient 3-provider LLM & multimodal gateway driven solely by backend/config.json."""

    def __init__(
        self,
        config: AppConfig | None = None,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rand_fn: Callable[[], float] = random.random,
        *,
        allow_failover: bool = True,
    ) -> None:
        self.config = config or get_config()
        # Instance default; the benchmark's strict mode sets False so every answer comes from the model it names.
        self.allow_failover = allow_failover
        self._external_client = client
        self._clock = clock
        # model_id -> [consecutive transient failures, monotonic time the circuit stays open until]
        self._breakers: dict[str, list[float]] = {}
        self._sleep_fn = sleep_fn
        self._rand_fn = rand_fn
        self.limiters: dict[str, TokenBucketLimiter] = {}
        for name, prov in self.config.providers.items():
            if (prov.tpm_enabled and prov.tpm_limit) or prov.rpm_limit:
                self.limiters[name] = TokenBucketLimiter(
                    # tpm_enabled=False means no token budget at this level (RPM may still apply).
                    tpm_limit=(prov.tpm_limit if prov.tpm_enabled and prov.tpm_limit else 10_000_000),
                    burst_tokens=prov.tpm_burst if prov.tpm_enabled else None,
                    rpm_limit=prov.rpm_limit,
                    clock=clock,
                    sleep_fn=sleep_fn,
                )
        self.model_limiters: dict[str, TokenBucketLimiter] = {
            model_id: TokenBucketLimiter(
                tpm_limit=m.tpm_limit or 10_000_000,
                rpm_limit=m.rpm_limit,
                clock=clock,
                sleep_fn=sleep_fn,
            )
            for model_id, m in self.config.models.items()
            if m.tpm_limit or m.rpm_limit
        }
        self.error_counts: dict[str, int] = {
            "rate_limit": 0,
            "server": 0,
            "timeout": 0,
            "auth": 0,
            "config": 0,
            "parse": 0,
        }

    def _breaker_open(self, model_id: str) -> bool:
        state = self._breakers.get(model_id)
        return bool(state and state[1] > self._clock())

    def _breaker_record(self, model_id: str, err: ProviderError | None) -> None:
        """Close the circuit on success; open it after N consecutive transient failures (re-opens on a failed probe)."""
        if err is None:
            self._breakers.pop(model_id, None)
            return
        if err.kind not in FAILOVER_KINDS:
            return
        prov = self.config.providers[self.config.models[model_id].provider]
        state = self._breakers.setdefault(model_id, [0.0, 0.0])
        state[0] += 1
        if state[0] >= prov.breaker_failure_threshold:
            state[1] = self._clock() + prov.breaker_cooldown_seconds

    def breaker_snapshot(self) -> dict[str, dict[str, Any]]:
        """Per-model circuit state for /v1/metrics (only models that have failed recently)."""
        now = self._clock()
        return {
            model_id: {
                "open": state[1] > now,
                "consecutive_failures": int(state[0]),
                "reopens_in_s": round(max(0.0, state[1] - now), 1),
            }
            for model_id, state in self._breakers.items()
        }

    def _ordered_failovers(
        self,
        primary_cfg: ModelConfig,
        err: ProviderError,
        media: MediaAttachment | None,
    ) -> list[str]:
        """Select ordered cross-provider failover models; 429/timeout prioritizes NVIDIA NIM."""
        prefer_rate_limit = err.kind in ("rate_limit", "timeout") or (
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
        needs_vision = media is not None and media.mime_type.startswith("image/")
        for cand in raw_candidates:
            if needs_vision and cand and cand in self.config.models and "vision" not in self.config.models[cand].role:
                # Never hand an image request to a text-only model: it would answer without seeing the image.
                continue
            if cand and cand in self.config.models and cand not in seen:
                seen.add(cand)
                ordered.append(cand)
        return ordered

    @staticmethod
    def _extract_reasoning_tokens(usage: dict[str, Any]) -> int:
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return int(details["reasoning_tokens"] or 0)
        if usage.get("reasoning_tokens") is not None:
            return int(usage["reasoning_tokens"] or 0)
        return 0

    async def _post_with_retry(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        max_retries: int = 2,
        max_total_wait_s: float = 3.0,
        **kwargs: Any,
    ) -> tuple[httpx.Response, float]:
        """Bounded exponential-backoff POST that never stalls longer than max_total_wait_s before failing over."""
        waited = 0.0
        for attempt_idx in range(max_retries + 1):
            try:
                resp = await client.post(url, **kwargs)
                resp.raise_for_status()
                return resp, round(waited * 1000.0, 3)
            except Exception as raw_exc:
                err = classify(raw_exc)
                if err.kind not in FAILOVER_KINDS or attempt_idx >= max_retries:
                    raise err from None
                if err.retry_after is not None:
                    delay = err.retry_after
                else:
                    delay = 0.5 * (2**attempt_idx) + self._rand_fn() * 0.25
                if waited + delay > max_total_wait_s:
                    raise err from None
                await self._sleep_fn(delay)
                waited += delay
        raise ProviderError("server", "Retry loop exhausted unexpectedly")

    @staticmethod
    def _aggregate_attempts(
        winner: ProviderResponse,
        attempts: list[Attempt],
        *,
        provider_failover: bool = False,
        failover_reason: str | None = None,
    ) -> ProviderResponse:
        winner.attempts = attempts
        winner.provider_failover = provider_failover
        winner.failover_reason = redact(failover_reason) if failover_reason else None
        winner.input_tokens = sum(a.input_tokens for a in attempts)
        winner.output_tokens = sum(a.output_tokens for a in attempts)
        winner.reasoning_tokens = sum(a.reasoning_tokens for a in attempts)
        winner.cost_usd = round(sum(a.cost_usd for a in attempts), 8)
        winner.queue_wait_ms = round(sum(a.queue_wait_ms for a in attempts), 3)
        winner.tpm_wait_ms = winner.queue_wait_ms
        winner.retry_wait_ms = round(sum(a.retry_wait_ms for a in attempts), 3)
        winner.service_ms = round(sum(a.service_ms for a in attempts), 3)
        winner.latency_ms = round(winner.queue_wait_ms + winner.retry_wait_ms + winner.service_ms, 3)
        return winner

    async def _run_with_truncation_retry(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        model_cfg: ModelConfig,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None,
        seed: int | None,
    ) -> tuple[ProviderResponse | None, list[Attempt], ProviderError | None]:
        """Execute single attempt on model_id; if truncated, retry once at 2x budget (capped)."""
        resp1, att1, err1 = await self._invoke_single_attempt(
            client=client,
            model_id=model_id,
            model_cfg=model_cfg,
            messages=messages,
            media=media,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
        attempts: list[Attempt] = [att1]
        if err1 is not None or resp1 is None:
            return None, attempts, err1

        if not resp1.truncated:
            return resp1, attempts, None

        # Truncation is a budget problem, not a provider failure: never raise or fail over for it.
        # Retry once on the SAME model with a larger budget; if still truncated, return it flagged
        # (truncated=True) so the confidence gate can escalate.
        cap = model_cfg.max_completion_tokens_cap or (max_tokens * 2)
        doubled_budget = min(max_tokens * 2, cap)
        if model_cfg.tpm_limit:
            # A request whose reserved tokens exceed the per-minute limit can never be admitted (always 429).
            prompt_est = _estimate_request_tokens(messages, media, 0)
            doubled_budget = min(doubled_budget, model_cfg.tpm_limit - prompt_est)
        if doubled_budget <= max_tokens:
            return resp1, attempts, None

        resp2, att2, err2 = await self._invoke_single_attempt(
            client=client,
            model_id=model_id,
            model_cfg=model_cfg,
            messages=messages,
            media=media,
            temperature=temperature,
            max_tokens=doubled_budget,
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
        attempts.append(att2)
        if err2 is not None or resp2 is None:
            # The larger-budget retry failed outright; keep the flagged first answer.
            return resp1, attempts, None
        return resp2, attempts, None

    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        media: MediaAttachment | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        *,
        seed: int | None = None,
        allow_failover: bool | None = None,
    ) -> ProviderResponse:
        """Execute inference on model_id, failing over cross-provider if configured."""
        if model_id not in self.config.models:
            raise ProviderGatewayError("UNKNOWN_MODEL", f"Unknown model_id: {model_id}", False, kind="config")

        primary_cfg = self.config.models[model_id]
        effective_max_tokens = max_tokens if max_tokens is not None else primary_cfg.max_completion_tokens

        if self._external_client is not None:
            client = self._external_client
            owns_client = False
        else:
            client = httpx.AsyncClient()
            owns_client = True

        may_failover = self.allow_failover if allow_failover is None else allow_failover
        try:
            circuit_err = ProviderError("server", f"circuit open for {model_id} after repeated transient failures")
            if may_failover and self._breaker_open(model_id) and self._ordered_failovers(primary_cfg, circuit_err, media):
                # Skip a model that keeps failing for its cooldown rather than paying its retry budget again.
                resp = None
                attempts = [
                    Attempt(provider=primary_cfg.provider, model=model_id, ok=False, error_kind="server", breaker_open=True)
                ]
                primary_err = circuit_err
            else:
                resp, attempts, primary_err = await self._run_with_truncation_retry(
                    client=client,
                    model_id=model_id,
                    model_cfg=primary_cfg,
                    messages=messages,
                    media=media,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    reasoning_effort=reasoning_effort,
                    seed=seed,
                )
                self._breaker_record(model_id, primary_err)
            if resp is not None and primary_err is None:
                return self._aggregate_attempts(resp, attempts, provider_failover=False)

            assert primary_err is not None
            # Only transient failures (429 / 5xx / timeout) may fail over. Auth, config (400/404) and
            # parse errors must surface loudly instead of being silently answered by another model.
            if not may_failover or primary_err.kind not in FAILOVER_KINDS:
                raise ProviderGatewayError(
                    "PROVIDER_FAILED",
                    f"Primary model {model_id} failed: {primary_err.message}",
                    failover_attempted=False,
                    kind=primary_err.kind,
                    status_code=primary_err.status,
                    attempts=attempts,
                )

            candidates = self._ordered_failovers(primary_cfg, primary_err, media)
            if not candidates:
                raise ProviderGatewayError(
                    "PROVIDER_FAILED",
                    f"Primary model {model_id} failed: {primary_err.message}",
                    failover_attempted=False,
                    kind=primary_err.kind,
                    status_code=primary_err.status,
                    attempts=attempts,
                )

            errors: list[str] = []
            attempted_any = False
            all_attempts = list(attempts)
            last_err: ProviderError = primary_err

            for failover_id in candidates:
                failover_cfg = self.config.models[failover_id]
                prov_cfg = self.config.providers[failover_cfg.provider]
                if not prov_cfg.resolve_api_key() and len(candidates) > 1:
                    errors.append(f"{failover_id}: missing {prov_cfg.api_key_env}")
                    continue
                if self._breaker_open(failover_id) and failover_id != candidates[-1]:
                    errors.append(f"{failover_id}: circuit open")
                    continue
                attempted_any = True
                fb_max_tokens = max_tokens if max_tokens is not None else failover_cfg.max_completion_tokens
                # Do not leak primary provider's reasoning_effort into failover provider
                fb_resp, fb_attempts, fb_err = await self._run_with_truncation_retry(
                    client=client,
                    model_id=failover_id,
                    model_cfg=failover_cfg,
                    messages=messages,
                    media=media,
                    temperature=temperature,
                    max_tokens=fb_max_tokens,
                    reasoning_effort=None,
                    seed=seed,
                )
                all_attempts.extend(fb_attempts)
                self._breaker_record(failover_id, fb_err)
                if fb_resp is not None and fb_err is None:
                    return self._aggregate_attempts(
                        fb_resp,
                        all_attempts,
                        provider_failover=True,
                        failover_reason=f"{primary_cfg.provider}/{model_id} ({primary_err.kind}): {primary_err.message}",
                    )
                assert fb_err is not None
                last_err = fb_err
                errors.append(f"{failover_id}: {fb_err.message}")

            raise ProviderGatewayError(
                "ALL_PROVIDERS_FAILED",
                f"Primary ({model_id}: {primary_err.message}) and failover ({'; '.join(errors)}) failed",
                failover_attempted=attempted_any,
                kind=last_err.kind,
                status_code=last_err.status,
                attempts=all_attempts,
            )
        finally:
            if owns_client:
                await client.aclose()

    async def _invoke_single_attempt(
        self,
        client: httpx.AsyncClient,
        model_id: str,
        model_cfg: ModelConfig,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None = None,
        seed: int | None = None,
    ) -> tuple[ProviderResponse | None, Attempt, ProviderError | None]:
        provider_cfg = self.config.providers[model_cfg.provider]
        limiter = self.limiters.get(model_cfg.provider)
        has_reasoning = bool(
            (model_cfg.provider == "groq" and (reasoning_effort or model_cfg.reasoning_effort))
            or model_cfg.thinking_level
        )
        est_tokens = _estimate_request_tokens(messages, media, max_tokens, has_reasoning=has_reasoning)
        wait_ms = await limiter.acquire(est_tokens) if limiter is not None else 0.0
        model_limiter = self.model_limiters.get(model_id)
        if model_limiter is not None:
            wait_ms += await model_limiter.acquire(est_tokens)

        # Per-model timeout is authoritative (reasoning models need longer than the provider default).
        timeout = model_cfg.timeout_seconds or provider_cfg.timeout_seconds
        t0 = time.perf_counter()

        try:
            api_key = provider_cfg.resolve_api_key()
            if not api_key:
                raise ProviderError("auth", f"Missing API key in env var {provider_cfg.api_key_env}")

            effective_effort = reasoning_effort if reasoning_effort is not None else model_cfg.reasoning_effort
            applied_effort: str | None = None
            if model_cfg.provider == "groq" and effective_effort is not None:
                if model_cfg.allowed_reasoning_efforts and effective_effort not in model_cfg.allowed_reasoning_efforts:
                    raise ProviderError(
                        "config",
                        f"{model_id}: reasoning_effort={effective_effort!r} not in {model_cfg.allowed_reasoning_efforts}",
                    )
                applied_effort = effective_effort
            elif reasoning_effort is not None and model_cfg.provider != "groq":
                raise ProviderError(
                    "config",
                    f"reasoning_effort is only supported on Groq models, not provider={model_cfg.provider!r}",
                )

            if model_cfg.provider in ("groq", "nvidia_nim"):
                if model_cfg.role == "audio_transcription":
                    resp = await self._call_groq_whisper(
                        client, provider_cfg, api_key, model_id, model_cfg, media, timeout
                    )
                else:
                    resp = await self._call_openai_chat(
                        client,
                        provider_cfg,
                        api_key,
                        model_id,
                        model_cfg,
                        messages,
                        media if model_cfg.provider == "nvidia_nim" else None,
                        temperature,
                        max_tokens,
                        applied_effort,
                        seed,
                        timeout,
                        limiter,
                    )
            elif model_cfg.provider == "google_ai_studio":
                resp = await self._call_gemini(
                    client,
                    provider_cfg,
                    api_key,
                    model_id,
                    model_cfg,
                    messages,
                    media,
                    temperature,
                    max_tokens,
                    timeout,
                )
            else:
                raise ProviderError("config", f"Unsupported provider {model_cfg.provider!r}")

            if limiter is not None:
                limiter.reconcile(est_tokens, resp.input_tokens + resp.output_tokens)
            if model_limiter is not None:
                model_limiter.reconcile(est_tokens, resp.input_tokens + resp.output_tokens)

            resp.tpm_wait_ms = wait_ms
            resp.queue_wait_ms = wait_ms
            resp.latency_ms = round(wait_ms + resp.retry_wait_ms + resp.service_ms, 3)

            attempt = Attempt(
                provider=model_cfg.provider,
                model=model_id,
                ok=True,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                queue_wait_ms=wait_ms,
                retry_wait_ms=resp.retry_wait_ms,
                service_ms=resp.service_ms,
                cost_usd=resp.cost_usd,
                truncated=resp.truncated,
            )
            return resp, attempt, None

        except Exception as raw_exc:
            err = classify(raw_exc)
            self.error_counts[err.kind] = self.error_counts.get(err.kind, 0) + 1
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            attempt = Attempt(
                provider=model_cfg.provider,
                model=model_id,
                ok=False,
                error_kind=err.kind,
                queue_wait_ms=wait_ms,
                service_ms=round(elapsed_ms, 3),
            )
            return None, attempt, err

    async def _call_openai_chat(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        model_cfg: ModelConfig,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float | None,
        max_tokens: int,
        reasoning_effort: str | None,
        seed: int | None,
        timeout: float,
        limiter: TokenBucketLimiter | None,
    ) -> ProviderResponse:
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

        payload: dict[str, object] = {
            "model": model_id,
            "messages": wire_messages,
        }
        eff_temp = temperature if temperature is not None else model_cfg.temperature
        if eff_temp is not None:
            payload["temperature"] = eff_temp
        eff_seed = seed if seed is not None else model_cfg.seed
        if eff_seed is not None:
            payload["seed"] = eff_seed

        if model_cfg.provider == "groq":
            payload["max_completion_tokens"] = max_tokens
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort
        else:
            payload["max_tokens"] = max_tokens

        t_service = time.perf_counter()
        resp, retry_wait_ms = await self._post_with_retry(
            client,
            url,
            max_retries=provider_cfg.max_retries,
            max_total_wait_s=provider_cfg.retry_budget_seconds,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        service_ms = max(0.0, (time.perf_counter() - t_service) * 1000.0 - retry_wait_ms)

        rem_header = resp.headers.get("x-ratelimit-remaining-tokens")
        if limiter is not None and rem_header and rem_header.isdigit():
            limiter.sync_remaining(int(rem_header))

        try:
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("Empty choices array in response")
            choice0 = choices[0]
            finish_reason = choice0.get("finish_reason")
            msg_obj = choice0.get("message") or {}
            raw_text = msg_obj.get("content")
            text = "" if raw_text is None else str(raw_text)
        except Exception as parse_exc:
            raise ProviderError("parse", f"Invalid JSON/choices from {model_cfg.provider}: {redact(str(parse_exc))}")

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        reasoning_tokens = self._extract_reasoning_tokens(usage)
        cost_usd = model_cfg.compute_cost_usd(in_tok, out_tok)
        truncated = finish_reason == "length"

        return ProviderResponse(
            text=text,
            model=model_id,
            provider=model_cfg.provider,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(service_ms + retry_wait_ms, 3),
            cost_usd=cost_usd,
            retry_wait_ms=retry_wait_ms,
            service_ms=round(service_ms, 3),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            reasoning_tokens=reasoning_tokens,
            reasoning_effort=reasoning_effort,
            truncated=truncated,
            cost_is_estimated=(model_cfg.pricing_basis == "imputed_free_tier"),
        )

    @staticmethod
    def _estimate_audio_seconds(audio_bytes: bytes) -> float:
        """Extract exact duration from WAV headers or estimate from raw PCM byte length."""
        if len(audio_bytes) >= 44 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate > 0 and frames > 0:
                        return max(0.1, frames / float(rate))
            except Exception:
                pass
            byte_rate = struct.unpack("<I", audio_bytes[28:32])[0]
            if byte_rate > 0:
                payload_bytes = max(0, len(audio_bytes) - 44)
                return max(0.1, payload_bytes / float(byte_rate))
        return max(0.1, len(audio_bytes) / 32_000.0)

    async def _call_groq_whisper(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        model_cfg: ModelConfig,
        media: MediaAttachment | None,
        timeout: float,
    ) -> ProviderResponse:
        if media is None or not media.mime_type.startswith("audio/"):
            raise ProviderError("config", "Whisper transcription requires an audio/* attachment")
        url = f"{provider_cfg.base_url.rstrip('/')}/audio/transcriptions"
        ext = "wav" if media.mime_type == "audio/wav" else "mp3"
        raw_bytes = base64.b64decode(media.data_base64)
        audio_seconds = self._estimate_audio_seconds(raw_bytes)
        headers = {"Authorization": f"Bearer {api_key}"}
        files = {"file": (f"audio.{ext}", raw_bytes, media.mime_type)}
        data = {"model": model_id, "response_format": "verbose_json"}

        t_service = time.perf_counter()
        resp, retry_wait_ms = await self._post_with_retry(
            client,
            url,
            max_retries=provider_cfg.max_retries,
            max_total_wait_s=provider_cfg.retry_budget_seconds,
            headers=headers,
            files=files,
            data=data,
            timeout=timeout,
        )
        service_ms = max(0.0, (time.perf_counter() - t_service) * 1000.0 - retry_wait_ms)
        body = resp.json()
        transcript = str(body.get("text", "")).strip()
        reported_dur = float(body.get("duration") or audio_seconds)
        approx_in = max(1, int(math.ceil(reported_dur * 25.0)))
        approx_out = max(1, math.ceil(len(transcript) / 4))
        cost_usd = model_cfg.compute_cost_usd(approx_in, approx_out, audio_duration_s=reported_dur)

        return ProviderResponse(
            text=transcript,
            model=model_id,
            provider=model_cfg.provider,
            input_tokens=approx_in,
            output_tokens=approx_out,
            latency_ms=round(service_ms + retry_wait_ms, 3),
            cost_usd=cost_usd,
            retry_wait_ms=retry_wait_ms,
            service_ms=round(service_ms, 3),
            cost_is_estimated=True,
        )

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        provider_cfg: ProviderConfig,
        api_key: str,
        model_id: str,
        model_cfg: ModelConfig,
        messages: list[dict[str, str]],
        media: MediaAttachment | None,
        temperature: float | None,
        max_tokens: int,
        timeout: float,
    ) -> ProviderResponse:
        url = f"{provider_cfg.base_url.rstrip('/')}/models/{model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        parts: list[dict[str, Any]] = []
        prompt_text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        parts.append({"text": prompt_text})
        if media is not None:
            parts.append({"inline_data": {"mime_type": media.mime_type, "data": media.data_base64}})

        gen_cfg: dict[str, Any] = {"maxOutputTokens": max_tokens}
        eff_temp = temperature if temperature is not None else model_cfg.temperature
        if eff_temp is not None:
            gen_cfg["temperature"] = eff_temp
        if model_cfg.thinking_level is not None:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": model_cfg.thinking_level}

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }

        t_service = time.perf_counter()
        resp, retry_wait_ms = await self._post_with_retry(
            client,
            url,
            max_retries=provider_cfg.max_retries,
            max_total_wait_s=provider_cfg.retry_budget_seconds,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        service_ms = max(0.0, (time.perf_counter() - t_service) * 1000.0 - retry_wait_ms)

        try:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise ValueError("Gemini response contained no candidates")
            cand0 = candidates[0]
            finish_reason = cand0.get("finishReason")
            out_parts = (cand0.get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in out_parts if isinstance(p, dict))
        except Exception as parse_exc:
            raise ProviderError("parse", f"Invalid Gemini response payload: {redact(str(parse_exc))}")

        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        cand_tok = int(usage.get("candidatesTokenCount") or 0)
        thoughts_tok = int(usage.get("thoughtsTokenCount") or 0)
        out_tok = cand_tok + thoughts_tok
        cost_usd = model_cfg.compute_cost_usd(in_tok, out_tok)
        truncated = finish_reason == "MAX_TOKENS"

        return ProviderResponse(
            text=text,
            model=model_id,
            provider=model_cfg.provider,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(service_ms + retry_wait_ms, 3),
            cost_usd=cost_usd,
            retry_wait_ms=retry_wait_ms,
            service_ms=round(service_ms, 3),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            reasoning_tokens=thoughts_tok,
            truncated=truncated,
            cost_is_estimated=(model_cfg.pricing_basis == "imputed_free_tier"),
        )
