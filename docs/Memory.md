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
phase: Phase 2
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

---

## Phase 2 — 6-Component DAG, 3-Provider Failover, CRAG, SymPy Sandbox & Bandit (`2026-12-03`)

> [!success] Gate Status: PASS
> All 13 pytest tests (`7` Phase 1 + `6` Phase 2) passed in `7.63s` (`pytest` on Python `3.13.6` in `.venv`), verifying the 3-provider gateway (Groq + Google AI Studio + NVIDIA NIM, zero Cerebras), Groq 8K TPM token-bucket pacer, embedded Qdrant CRAG grading, zero-`eval()` AST+SymPy sandbox, LinUCB SQLite bandit, and end-to-end `POST /v1/infer` SSE & JSON across all 4 query domains with `max_hops <= 2`.

### 1. 3-Provider Gateway & Token-Bucket TPM Pacer

- **Providers Configured in `backend/config.json`:** `groq` (`https://api.groq.com/openai/v1`, `tpm_limit: 8000`, `tpm_burst: 8000`, `tpm_enabled: true`), `google_ai_studio` (`https://generativelanguage.googleapis.com/v1beta`), and `nvidia_nim` (`https://integrate.api.nvidia.com/v1` via `NVIDIA_API_KEY`).
- **Universal Failover Verified:** Groq `429` and `ReadTimeout` route to `deepseek-ai/deepseek-v4.1-flash` (`nvidia_nim`); Gemini Vision `429` routes to `nvidia/nemotron-3.5-super-vl-120b-a12b` (`nvidia_nim`); HTTP `503` compatibility path verified in Phase 1 suite.
- **TPM Pacer Verified:** `TokenBucketLimiter` deterministically computes exact virtual-debt wait (`6000 + 4000` tokens against `8000` TPM capacity triggers `15.0s` pacing sleep).

### 2. Sandboxed SymPy / AST Evaluator & Embedded Qdrant CRAG

- **SymPy Sandbox (`backend/app/dag/math_tool.py`):** Verified `0` raw `eval()`, `exec()`, or `sympify()` calls; `10/10` exact matches across `eval/calibration.jsonl` `math_symbolic` queries (`64`, `1/2`, `480`, `210`, `8*x**3 - 36*x**2 + 54*x - 27`, `-5`, `3`, `120`, `272`, `385`) and `exit_code=2` rejection on unsafe payloads (`__import__`, `__class__.__mro__`, `eval(...)`, `2**99999`).
- **Embedded Qdrant CRAG (`backend/app/dag/crag.py`):** Indexed `30` documents from `backend/data/corpus.jsonl` into embedded persistent Qdrant (`backend/data/qdrant_db`, `neuroroute_corpus`, dense `BAAI/bge-small-en-v1.5` + sparse BM25 RRF fusion) and verified `Correct` (`0.7221`, `doc_01`/`doc_02`), `Ambiguous` (`0.7103`, `doc_16`/`doc_15`), and `Incorrect` (`0.2907`) grading.

### 3. Pytest Verification Output (Phase 1 + Phase 2)

Command executed after final code edit:
```powershell
.\.venv\Scripts\python.exe -m pytest -v -o cache_dir=.venv/.pytest_cache backend/tests/test_phase1.py backend/tests/test_phase2.py
```

Observed results (`13 passed in 7.63s`):
- `backend/tests/test_phase1.py` (`7/7 PASSED`)
- `test_three_provider_config_and_zero_cerebras` — `PASSED`
- `test_groq_and_gemini_nvidia_nim_failover_and_tpm_pacer` — `PASSED`
- `test_sympy_sandbox_safety_and_correctness` — `PASSED`
- `test_crag_embedded_qdrant_grading` — `PASSED`
- `test_bandit_linucb_persistence_and_updates` — `PASSED`
- `test_end_to_end_fastapi_sse_and_json_across_all_4_domains` — `PASSED` (`GET /v1/health`, `GET /v1/metrics`, `POST /v1/infer` SSE + JSON across `factual_qa`, `rag_multihop`, `math_symbolic`, `multimodal_high_risk` vision+audio, `cache_hit`, `high_assurance` verifier, and bounded `hops_used <= 2` gate escalation)

### 4. Implemented Phase 2 Artifacts

- Gateway & Config: `backend/config.json`, `backend/app/config.py`, `backend/app/gateway/providers.py`
- 6-Component DAG & Bandit: `backend/app/dag/crag.py`, `backend/app/dag/math_tool.py`, `backend/app/dag/multimodal.py`, `backend/app/dag/verifier.py`, `backend/app/dag/gate.py`, `backend/app/router/bandit.py`, `backend/app/dag/executor.py`
- FastAPI API & Tests: `backend/app/main.py`, `backend/tests/test_phase2.py`
