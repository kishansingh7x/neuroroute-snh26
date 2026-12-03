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
phase: Phase 3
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

---

## Phase 3 — Next.js Live DAG Observability Console & LinUCB Telemetry Dashboard (`2026-12-03`)

> [!success] Gate Status: PASS
> Static Next.js (`16.5.0`, App Router, `output: 'export'`, TypeScript `5.8`, Tailwind CSS `4.3.5`, Recharts `3.11.3`) built cleanly into `frontend/out/` with `0` TypeScript errors, `0` ESLint errors/warnings, `0` `unslop-anything` static detector findings across `10` scanned files, `0` hardcoded URLs/ports in `frontend/src/`, and `13/13` backend pytest tests passing (`7.91s`) with enriched telemetry contracts.

### 1. Environment Configuration & Zero-Hardcoding Verification

- **`frontend/.env.example`:** Sets `NEXT_PUBLIC_API_BASE_URL=http://localhost:8000` (with `frontend/.env.local` gitignored via `.gitignore`).
- **Source Scan:** `Select-String` over `frontend/src` and `frontend/next.config.ts` confirmed `0` matches for `localhost`, `8000`, `eval(`, or `exec(`. `frontend/src/lib/config.ts` resolves endpoints exclusively from `NEXT_PUBLIC_API_BASE_URL` (with `NEXT_PUBLIC_API_URL` fallback).

### 2. Implemented Frontend & Additive Backend Contracts

- **Query & SSE Execution Trace Console (`frontend/src/components/ConsoleApp.tsx`, `DagTracePanel.tsx`, `TelemetryInspector.tsx`, `frontend/src/lib/sse.ts`):**
  - Preset segmented control (`edge_low_latency`, `balanced`, `high_assurance`), 4-domain calibration quick-fill prompts (`factual_qa`, `multi_hop_rag`, `math_symbolic`, `multimodal_high_risk`), and optional base64 `MediaAttachment` upload (`image/png`, `image/jpeg`, `audio/wav`, `audio/mpeg`).
  - Incremental `POST /v1/infer` (`stream: true`) SSE parser rendering live `route_decision` (`router_source`, `domain`, `complexity_score`, `confidence`, `margin`, `pre_router_ms`, `bandit_arm`), DAG node state transitions (`math_tool`, `crag_rag`, `multimodal_vision`, `multimodal_audio`, `tier_1_small`, `tier_2_mid`, `tier_3_frontier`, `verifier`), `gate_check` signals, `token_delta` streaming, and `final_result` OTel telemetry ledger.
- **System Telemetry & LinUCB Bandit Dashboard (`frontend/src/components/SystemDashboard.tsx`):**
  - Polls `GET /v1/health` and `GET /v1/metrics` every `5000 ms` to render active providers (`groq`, `google_ai_studio`, `nvidia_nim`), semantic cache hit rate, pre-router vs. total latency breakdown, USD cost savings vs. `tier_3_frontier` baseline, domain routing distribution (Recharts), live LinUCB arm pulls/rewards/6-dim `theta` weights, and recent `traces.db` OTel spans.
- **Additive Backend Telemetry Enrichment:** Updated `backend/app/schemas.py` (`RouteDecisionEvent` optional `domain`, `confidence`, `margin`), `backend/app/dag/executor.py` (`neuroroute.pre_router_ms` span attribute), `backend/app/router/bandit.py` (`weights` / `total_reward` in `get_stats()`), and `backend/app/main.py` (`/v1/metrics` `avg_pre_router_ms`, `domain_distribution`, `frontier_baseline_cost_usd`, `cost_savings_pct`, `providers`).

### 3. Build, Lint, Anti-Slop & Backend Verification Output

Commands executed after final code edit:
```powershell
.\.venv\Scripts\python.exe -m pytest -v -o cache_dir=.venv/.pytest_cache backend/tests/test_phase1.py backend/tests/test_phase2.py
Set-Location frontend; npm run typecheck; npm run lint; npm run build
node .agents/skills/unslop-anything/scripts/detect.js frontend/src --platform web --json
```

Observed results:
- **Backend `pytest`:** `13 passed in 7.91s` (`backend/tests/test_phase1.py` + `backend/tests/test_phase2.py`).
- **`tsc --noEmit`:** Exited `0` (zero TypeScript errors).
- **`eslint .`:** Exited `0` (zero errors, zero warnings).
- **`next build` (`output: 'export'`):** Exited `0`; static routes `/` and `/_not-found` emitted to `frontend/out/` (`out/index.html` verified `True`).
- **`unslop-anything` Detector:** `filesScanned: 10`, `findings: []`, `unreadable: []`, `skipped: []`.

> [!note] Verification Scope Boundary
> Static build, TypeScript, ESLint, `unslop-anything` code scan, and backend `pytest` integration tests passed after the final edit. Visual headless browser screenshot inspection across `375px`/`768px`/`1280px`/`1920px` against a running Uvicorn + Next.js server was not executed in this step and remains queued for live deployment smoke verification in [[Phases#Phase 5: Production Deployment (AWS EC2 + Cloudflare Pages)|Phase 5]].

### 4. Implemented Phase 3 Artifacts

- Env & Build Config: `.gitignore`, `frontend/.env.example`, `frontend/package.json`, `frontend/next.config.ts`, `frontend/tsconfig.json`, `frontend/postcss.config.mjs`, `frontend/eslint.config.mjs`
- App & Libraries: `frontend/src/app/layout.tsx`, `frontend/src/app/globals.css`, `frontend/src/app/page.tsx`, `frontend/src/lib/config.ts`, `frontend/src/lib/types.ts`, `frontend/src/lib/sse.ts`
- Components: `frontend/src/components/ConsoleApp.tsx`, `frontend/src/components/DagTracePanel.tsx`, `frontend/src/components/TelemetryInspector.tsx`, `frontend/src/components/SystemDashboard.tsx`
