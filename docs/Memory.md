---
title: NeuroRoute Verified Execution Memory
aliases:
  - Memory
  - Verification Log
tags:
  - neuroroute
  - memory
  - telemetry
  - verification
phase: Phase 1
status: done
updated: 2026-12-03
---

# NeuroRoute Verified Execution Memory

> [!info] Purpose
> Canonical append-only log of verified code, dataset, test, latency, and benchmark evidence for NeuroRoute (`SNH-AI-02`). Cross-references: [[PRD]], [[Architecture]], [[Rules]], [[Phases]], [[Build-Tracker.base|Build-Tracker]].

---

## Phase 1 — Core Gateway, Pre-Router & Telemetry (`2026-12-03`)

> [!success] Gate Status: PASS
> All 7 Phase 1 verification tests passed in `3.50s` (`pytest` on Python `3.13.6` in `.venv`), with zero `litellm` dependency, verified `40 / 120` split isolation, mocked cross-provider failover, SQLite cache + OTel GenAI persistence, and sub-15 ms warm pre-router CPU latency.

### 1. Environment & Dependency Verification

- **Python Virtual Environment:** `.venv` created via `py -3.13 -m venv .venv` (`Python 3.13.6`).
- **Installed Core Packages (`backend/requirements.txt`):** `fastapi-0.165.0`, `pydantic-2.14.4`, `httpx-0.29.0`, `onnxruntime-1.32.0`, `semantic-router-1.3.1`, `fastembed-0.9.1`, `qdrant-client-1.20.0`, `sympy-1.14.0`, `opentelemetry-api-1.45.3`, `opentelemetry-sdk-1.45.3`, `pytest-9.2.0`.
- **Blacklist Check:** Verified `litellm` is absent (`importlib.util.find_spec("litellm") is None`).

### 2. Deterministic Dataset & Split Isolation (`40 / 120`)

Command executed:
```powershell
.\.venv\Scripts\python.exe eval/build_dataset.py
```
Observed output:
- `backend/data/corpus.jsonl`: `30` grounded technical corpus documents (`doc_01`..`doc_30`).
- `eval/calibration.jsonl`: `40` queries (`10` per domain: `factual_qa`, `rag_multihop`, `math_symbolic`, `multimodal_high_risk`), generated with `seed=20261203`.
- `eval/test.jsonl`: `120` queries (`30` per domain), **zero overlap** by `id` or `query` text against `eval/calibration.jsonl`, and all `supporting_doc_ids` verified against `backend/data/corpus.jsonl`.

### 3. Pre-Router Latency & Fallback Measurements (CPU)

Measured across all `40` queries in `eval/calibration.jsonl` after `.fit_calibration()` and `.warmup()` with `backend/models/router_model.onnx` absent (automatic fallback to `semantic-router` `BAAI/bge-small-en-v1.5` + `BM25Encoder`):

| Metric | Observed CPU Latency (`ms`) | Target Budget |
|---|---:|---:|
| Stage A Guard (`min_ms`) | `0.02` | `< 2.0` |
| Pre-Router `median_ms` | `7.99` | `< 15.0` |
| Pre-Router `p95_ms` | `10.28` | `< 15.0` |
| Pre-Router `max_ms` | `25.01` | — |

### 4. Pytest Verification Output

Command executed after final code edit:
```powershell
.\.venv\Scripts\python.exe -m pytest -v -o cache_dir=.venv/.pytest_cache backend/tests/test_phase1.py
```

Observed results (`7 passed in 3.50s`):
- `test_config_zero_hardcoding_and_no_litellm` — `PASSED`
- `test_schemas_and_sse_serialization` — `PASSED`
- `test_dataset_split_isolation_40_120` — `PASSED`
- `test_provider_gateway_and_cross_provider_failover` — `PASSED` (simulated Groq HTTP 503 failover to Google AI Studio `gemini-3.5-flash-lite` with exact token & cost calculation)
- `test_sqlite_prompt_hash_and_category_aware_semantic_cache` — `PASSED` (exact prompt-hash hit, same-category/preset semantic hit, cross-category & cross-preset miss isolation)
- `test_otel_genai_spans_persisted_to_sqlite` — `PASSED` (`gen_ai.request.model`, `gen_ai.system`, `input_tokens`, `output_tokens`, `latency_ms`, `cost_usd` verified in `otel_spans`)
- `test_guards_and_zero_llm_pre_router_fallback_and_latency` — `PASSED` (deterministic `<2 ms` guards, `test.jsonl` calibration guard `ValueError`, automatic semantic fallback when `.onnx` absent, all 6 probe queries `<15 ms`)

### 5. Implemented Phase 1 Artifacts

- Config & Schemas: `.env.example`, `backend/config.json`, `backend/requirements.txt`, `backend/app/config.py`, `backend/app/schemas.py`
- Dataset Builder: `eval/build_dataset.py`
- Gateway, Cache & Telemetry: `backend/app/gateway/providers.py`, `backend/app/gateway/cache.py`, `backend/app/telemetry/otel.py`
- Zero-LLM Pre-Router: `backend/app/router/guards.py`, `backend/app/router/semantic.py`, `backend/app/router/onnx_clf.py`
- Verification Suite: `backend/tests/test_phase1.py`
