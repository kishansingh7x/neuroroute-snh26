"""Typed configuration loader for backend/config.json and .env secrets."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "backend" / "config.json"


class ServiceConfig(BaseModel):
    name: str
    version: str
    max_hops: int = Field(ge=1, le=2)


class ProviderConfig(BaseModel):
    base_url: str
    api_key_env: str
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0, default=1)
    tpm_limit: int | None = Field(default=None, gt=0)
    tpm_burst: int | None = Field(default=None, gt=0)
    tpm_enabled: bool = False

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
    failover_model: str | None = None
    rate_limit_failover_model: str | None = None

    def compute_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        """Compute exact USD cost from configured per-1M-token pricing."""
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
    min_answer_chars: int = Field(ge=1)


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
    router: RouterConfig
    cache: CacheConfig
    rag: RagConfig
    bandit: BanditConfig
    gate: GateConfig
    dataset: DatasetConfig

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
