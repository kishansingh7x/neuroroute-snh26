"""Typed configuration loader for backend/config.json and .env secrets."""

from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "backend" / "config.json"

_TIER_RANK: dict[str, int] = {
    "tier_1_small": 1,
    "multimodal_audio": 1,
    "nim_text_failover": 1,
    "tier_2_mid": 2,
    "multimodal_vision": 2,
    "tier_2_3_failover_vision": 2,
    "nim_vision_failover": 2,
    "tier_3_frontier": 3,
}


class ServiceConfig(BaseModel):
    name: str
    version: str
    max_hops: int = Field(ge=1, le=2)
    request_timeout_seconds: float = Field(default=60.0, gt=0)
    # Request limits enforced at /v1/infer before any provider is called (cost and abuse guard).
    max_query_chars: int = Field(default=4000, gt=0)
    max_media_bytes: int = Field(default=10_485_760, gt=0)


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0, default=2)
    retry_budget_seconds: float = Field(default=3.0, gt=0)
    tpm_limit: int | None = Field(default=None, gt=0)
    tpm_burst: int | None = Field(default=None, gt=0)
    tpm_enabled: bool = False
    rpm_limit: int | None = None
    # Circuit breaker: after this many consecutive transient failures (429 / 5xx / timeout) a model is skipped
    # for the cooldown and requests go straight to its failover, instead of paying the retry budget every time.
    breaker_failure_threshold: int = Field(default=3, ge=1)
    breaker_cooldown_seconds: float = Field(default=30.0, gt=0)

    def resolve_api_key(self) -> str:
        """Read provider API key from environment without hardcoding."""
        return os.getenv(self.api_key_env, "").strip()


class ModelConfig(BaseModel):
    provider: str
    tier: str
    role: str
    input_per_1m_usd: float = Field(ge=0)
    output_per_1m_usd: float = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    max_completion_tokens: int = Field(gt=0, default=2048)
    max_completion_tokens_cap: int | None = Field(default=None, gt=0)
    allowed_reasoning_efforts: list[str] = Field(default_factory=list)
    reasoning_effort: str | None = None
    thinking_level: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    pricing_basis: Literal["per_token", "imputed_free_tier", "per_audio_second"] = "per_token"
    audio_per_hour_usd: float | None = Field(default=None, ge=0)
    price_source_url: str | None = None
    price_retrieved_at: str | None = None
    failover_model: str | None = None
    rate_limit_failover_model: str | None = None
    # Optional per-model limits for models whose quota is below the provider's (e.g. Preview models).
    tpm_limit: int | None = Field(default=None, gt=0)
    rpm_limit: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_reasoning_effort(self) -> ModelConfig:
        if self.reasoning_effort is not None:
            if not self.allowed_reasoning_efforts:
                raise ValueError(
                    f"Model tier={self.tier!r} (provider={self.provider!r}) sets "
                    f"reasoning_effort={self.reasoning_effort!r} but allowed_reasoning_efforts is empty"
                )
            if self.reasoning_effort not in self.allowed_reasoning_efforts:
                raise ValueError(
                    f"reasoning_effort={self.reasoning_effort!r} not in "
                    f"allowed_reasoning_efforts={self.allowed_reasoning_efforts}"
                )
        if (
            self.max_completion_tokens_cap is not None
            and self.max_completion_tokens > self.max_completion_tokens_cap
        ):
            raise ValueError(
                f"max_completion_tokens ({self.max_completion_tokens}) exceeds "
                f"max_completion_tokens_cap ({self.max_completion_tokens_cap})"
            )
        return self

    def compute_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        audio_duration_s: float | None = None,
    ) -> float:
        """Compute exact USD cost from configured per-1M-token or per-audio-second pricing."""
        if self.pricing_basis == "per_audio_second" and self.audio_per_hour_usd is not None:
            billed_seconds = max(10.0, float(audio_duration_s or 10.0))
            return round((billed_seconds / 3600.0) * self.audio_per_hour_usd, 8)
        return round(
            (input_tokens / 1_000_000.0) * self.input_per_1m_usd
            + (output_tokens / 1_000_000.0) * self.output_per_1m_usd,
            8,
        )


class PresetConfig(BaseModel):
    lambda_weight: float = Field(alias="lambda", gt=0)
    target_latency_ms: int = Field(gt=0)
    initial_tier: str
    enable_verifier: bool

    model_config = {"populate_by_name": True}


class RouterConfig(BaseModel):
    pre_router_budget_ms: float = Field(gt=0)
    guard_budget_ms: float = Field(gt=0)
    onnx_model_path: str
    embedding_model: str
    semantic_threshold: float = Field(ge=0.0, le=1.0)
    onnx_confidence_threshold: float = Field(ge=0.0, le=1.0)


class CacheConfig(BaseModel):
    sqlite_path: str
    semantic_similarity_threshold: float = Field(ge=0.0, le=1.0)
    ttl_seconds: int = Field(gt=0)


class RagConfig(BaseModel):
    qdrant_path: str
    collection_name: str
    top_k: int = Field(ge=1, default=4)
    rrf_k: int = Field(ge=1, default=60)
    correct_threshold: float = Field(ge=0.0, le=1.0)
    ambiguous_threshold: float = Field(ge=0.0, le=1.0)


class BanditConfig(BaseModel):
    alpha: float = Field(gt=0.0)
    cost_ceiling_usd: float = Field(gt=0.0)
    arms: list[str]


class GateConfig(BaseModel):
    min_router_margin: float = Field(ge=0.0, le=1.0)
    min_confident_margin: float = Field(ge=0.0, le=1.0, default=0.002)
    min_answer_chars: int = Field(ge=1)
    # Share of numbers in a retrieval answer that must appear in the retrieved context or the question.
    min_grounded_number_ratio: float = Field(ge=0.0, le=1.0, default=1.0)


class DatasetConfig(BaseModel):
    seed: int
    corpus_path: str
    calibration_path: str
    test_path: str
    calibration_per_domain: int = Field(gt=0)
    test_per_domain: int = Field(gt=0)
    domains: list[str]


PresetName = Literal["edge_low_latency", "balanced", "high_assurance"]


class AppConfig(BaseModel):
    service: ServiceConfig
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    tier_routing: dict[str, str]
    presets: dict[PresetName, PresetConfig]
    reasoning_effort_by_preset: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    router: RouterConfig
    cache: CacheConfig
    rag: RagConfig
    bandit: BanditConfig
    gate: GateConfig
    dataset: DatasetConfig
    config_warnings: list[str] = Field(default_factory=list)

    @field_validator("models")
    @classmethod
    def validate_failover_models(cls, models: dict[str, ModelConfig]) -> dict[str, ModelConfig]:
        for name, cfg in models.items():
            if cfg.failover_model and cfg.failover_model not in models:
                raise ValueError(f"Model {name!r} references unknown failover_model {cfg.failover_model!r}")
            if cfg.rate_limit_failover_model and cfg.rate_limit_failover_model not in models:
                raise ValueError(
                    f"Model {name!r} references unknown rate_limit_failover_model {cfg.rate_limit_failover_model!r}"
                )
        return models

    @model_validator(mode="after")
    def _validate_cross_references(self) -> AppConfig:
        for name, m_cfg in self.models.items():
            if m_cfg.provider not in self.providers:
                raise ValueError(f"Model {name!r} references unknown provider {m_cfg.provider!r}")
            primary_rank = _TIER_RANK.get(m_cfg.tier, 2)
            for label, target in (
                ("failover_model", m_cfg.failover_model),
                ("rate_limit_failover_model", m_cfg.rate_limit_failover_model),
            ):
                if target is not None:
                    target_rank = _TIER_RANK.get(self.models[target].tier, 2)
                    if target_rank < primary_rank:
                        msg = (
                            f"Model {name!r} ({m_cfg.tier}) has lower-tier {label} "
                            f"{target!r} ({self.models[target].tier})."
                        )
                        self.config_warnings.append(msg)
                        warnings.warn(msg, UserWarning, stacklevel=2)
        for preset_name, effort_map in self.reasoning_effort_by_preset.items():
            for model_name, effort in effort_map.items():
                if model_name not in self.models:
                    raise ValueError(
                        f"Preset {preset_name!r} reasoning_effort_by_preset references unknown model {model_name!r}"
                    )
                if effort is not None and effort not in self.models[model_name].allowed_reasoning_efforts:
                    raise ValueError(
                        f"Preset {preset_name!r} sets unsupported reasoning_effort={effort!r} on {model_name!r}"
                    )
        return self

    def resolve_reasoning_effort(self, model_name: str, preset: str | None) -> str | None:
        model_cfg = self.models[model_name]
        if preset and preset in self.reasoning_effort_by_preset:
            preset_map = self.reasoning_effort_by_preset[preset]
            if model_name in preset_map:
                return preset_map[model_name]
        return model_cfg.reasoning_effort

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a configured path relative to the repository root."""
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load environment variables from .env (if present) and parse backend/config.json."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    resolved = Path(config_path) if config_path else Path(
        os.getenv("NEUROROUTE_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
    )
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    with resolved.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return AppConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached singleton accessor for runtime modules."""
    return load_config()
