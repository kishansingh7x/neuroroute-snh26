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
phase: Phase 5
status: done
updated: 2026-12-06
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

---

## Phase 4 — Benchmark Harness, Graders & Audit Fixes (`2026-12-06`)

> [!success] Gate Status: PASS (live benchmark re-run, strict graders)
> `111/111` backend tests pass, the gold audit reports `0` problems, the frontend builds cleanly, and the live
> 5-configuration benchmark was re-run on `eval/test.jsonl` (results in §4). The earlier live benchmark
> (2026-12-04) is **withdrawn**: its grader accepted wrong answers and one gold was wrong.

### 1. Fixes (root cause → change)

| Area | Root cause | Fix |
|---|---|---|
| Grading | substring / sorted-character matching passed "164" for `64`, "NOT 64", wrong RAG facts | `eval/graders.py`: SymPy value equivalence through the sandbox AST parser (no `eval`), bounded answer spans, form check for factor/expand, word-boundary + negation-guarded facts, every RAG fact required; multimodal = *not graded* |
| Gold | `math_033` population variance of `[4, 8, 6, 5, 3, 4]` recorded as `17/6` | corrected to `8/3` in generator and `eval/test.jsonl`; `eval/check_gold.py` cross-checks every math gold against SymPy and every RAG figure against its supporting docs |
| Dataset integrity | held-out split could change silently | `eval/locks.json` SHA-256 (LF-normalised) + changelog; generator reproduces all three files byte-for-byte (CR-insensitive) |
| Corpus honesty | `doc_01`/`doc_02` stated specs for SpectoV's real DefXV product | specced device renamed to fictional `Lumora-7 (synthetic reference device)` |
| Math tool | `solve(..., real x)` used a different Symbol → `[]`; blanket `simplify()` undid `factor()` | substitute the solve symbol; simplify numbers only |
| CRAG index | persisted Qdrant index reused when only the doc count matched | corpus content SHA-256 stored per point; mismatch → re-index |
| Gateway | 400/401/404 failed over silently; per-model timeout ignored; image could go to text model; truncation raised | transient-only failover, per-model timeout, vision-only failover for images, truncation retried once then flagged |
| Gate | only checked non-empty answers; `Incorrect` retrieval escalated to a model with no evidence | truncation + deterministic number-grounding signal (`gate.min_grounded_number_ratio = 0.75`); `Incorrect` fails without escalation and the prompt asks the model not to guess |
| Cache | 128-dim hashed bag-of-words: "Solara-9" vs "Solara-7" scored 0.97 and hit | semantic hit also requires identical salient tokens (numbers, digit-bearing identifiers, negations); calls moved off the event loop |
| Bandit | credited the selected arm even when another node answered; rewarded the escalated answer | update only when the selected arm produced the hop-1 answer; reward its own hop-1 gate result, charge full request cost |
| Harness | no per-query rows, no provenance, mock runs overwrote `docs/Benchmarks.md`, crashes on provider errors | `outcomes_<config>.jsonl`, git SHA + config/dataset hashes, 95% bootstrap CI, per-row error capture, `--no-failover`, mock → `eval/results/mock/` only, publishing refused for mock |
| UI | unmeasured latency hints, "<15 ms" shown as fact, replayed chunks labelled as live tokens | behaviour-only preset hints, "design target", "replaying final answer"; new **Benchmark** view reads `frontend/public/benchmark.json` (live runs only) with an explicit empty state |

### 2. Verification (commands run after the final edit)

```powershell
.\.venv\Scripts\python.exe -m pytest -q -o cache_dir=.venv/.pytest_cache backend/tests
.\.venv\Scripts\python.exe -m eval.check_gold
.\.venv\Scripts\python.exe -m eval.run_benchmark --mode mock --no-failover
Set-Location frontend; npx tsc --noEmit; npx eslint .; npx next build
```

Observed:
- **pytest:** `111 passed, 35 warnings in 52.72s` (after the final grader edit; was `75 passed` before the live-run grader tests were added). The warnings are the intended config warning that Tier-3 `qwen/qwen3.8-27b` fails over to the lower-tier `gemini-3.8-flash`.
- **check_gold:** `checked 160 rows, 0 problem(s)` (3 notes: `rag_015`/`rag_038` `2272 = 1184 + 1088`, `rag_027` `0.77 = 3.5 km × 0.22 dB/km`, verified as derived).
- **SymPy tool vs gold (all 40 math rows):** tool solves `37`, all `37` graded correct.
- **Mock benchmark (offline smoke test, not a quality measure):** `errors=0`, `failovers=0` in all 5 configs; `docs/Benchmarks.md` md5 unchanged before/after; tool-using configs `32.22% [23.3–42.2]` on 90 graded rows (= the SymPy-solved math rows plus 2 echo matches), echo-only configs `0.00%`, which is the expected result for echo answers.
- **Pre-router latency on this laptop (mock run):** p50 `37.2 ms` in `full_neuroroute`, so the `<15 ms` design target is **not met here**; it is labelled a target in the UI.
- **Frontend:** `tsc` exit `0`, `eslint` exit `0`, `next build` static export `3/3` pages; Benchmark view checked in the browser for both the populated (mock report placed in `out/` only) and empty states.

### 4. Live benchmark (2026-12-05/06, Groq, failover disabled)

Command (run by the user in PowerShell; outputs pasted back and kept in `eval/results/live/`):

```powershell
.\.venv\Scripts\python.exe -m eval.run_benchmark --mode live --no-failover --publish-md docs/Benchmarks.md --publish-ui frontend/public/benchmark.json
.\.venv\Scripts\python.exe -m eval.run_benchmark --rescore eval/results/live --publish-md docs/Benchmarks.md --publish-ui frontend/public/benchmark.json
```

90 graded rows per configuration (30 factual, 30 RAG, 30 math; 30 multimodal rows are *not graded*). Brackets = 95% bootstrap CI.

| Configuration | Accuracy | Excl. provider errors | Errors | P50 E2E | Cost |
|---|---:|---:|---:|---:|---:|
| `always_large_baseline` | 61.11% [51.1–71.1] | 67.90% [58.0–77.8] | 10 | 8641 ms | $0.1256 |
| `always_large_with_tools` | 85.56% [77.8–92.2] | 87.50% [80.7–94.3] | 2 | 2303 ms | $0.0763 |
| `router_only` | 63.33% [53.3–73.3] | 63.33% | 0 | 2314 ms | $0.0287 |
| `router_plus_tools` | 86.67% [78.9–93.3] | 86.67% | 0 | 2199 ms | $0.0349 |
| `full_neuroroute` | 84.44% [76.7–91.1] | 86.36% [78.4–93.2] | 3 | 2144 ms | $0.0364 |

Reading it honestly:
- The accuracy gain comes from **CRAG + the SymPy tool**, not from routing: `router_plus_tools` and `full_neuroroute` overlap `always_large_with_tools` within the CIs. Routing's contribution is **cost and latency**: −71% cost and ~4× lower P50 E2E than the large-model baseline at higher accuracy.
- Per domain (`full_neuroroute` vs baseline): factual 80.0% vs 90.0%, RAG 73.3% vs 0.0%, math 100% vs 93.3%. The baseline wins factual QA; RAG questions about the private corpus are unanswerable without retrieval.
- All 15 errors are Groq `429` on `qwen/qwen3.8-27b` (10 baseline, 2 with-tools, 3 full). Errors count as failures in the main accuracy column; the excl-errors column is reported next to it.
- Pre-router p50 `18.84 ms` in `full_neuroroute` (design target `<15 ms` not met on this laptop). The warm-cache workload hit rate is `19.33%`.

Rate-limit root cause and fix: Groq allows 8,000 TPM **per model** and reserves the full `max_completion_tokens` at admission. The gateway estimated output tokens below that and shared one Groq-wide bucket. Fixes:
- estimate the full output budget;
- per-model limiters (`ModelConfig.tpm_limit`/`rpm_limit`);
- the truncation-retry budget is capped at the model's TPM;
- `--max-retries`/`--retry-budget` are recorded in the report metadata.

After the fix the 8-query live smoke run had `errors=0` in all 5 configs. The remaining 429s in the full run were not retried away.

Grader changes made **after** inspecting live answers. Each was a correct answer rejected only because of its notation; all were applied to every configuration and come with must-fail tests:
- typography: NNBSP, non-breaking hyphens, `299 792`, `**bold**` values, `ranked`/`ranks`, unit abbreviations, `\boxed{}`, digits inside identifiers (`IPv4`);
- LaTeX/Unicode math: `\frac`/`\tfrac`, `\sqrt`, `√`, `e^{3x}`, `\sec^2 x`, `\cos 2x`, superscripts `²`/`⁷`, `×`/`·`;
- answer forms: `\approx`, `\quad (x \neq 4)`, `+ O(x^4)`, the last `\boxed{}` anywhere, the opening line when the answer leads with its result, and `x = 4` / `y = 3` on separate lines.

`regrade_diff` over the saved answers after the final grader edit: **38 → pass, 0 → fail**. Every flip was read by hand, and the genuinely wrong answer `math_020` (the model read `log(x, 2)` as base x) still fails. The re-grade raised the **baseline** from 43.33% to 61.11%, so NeuroRoute's lead shrank. That is the honest number.

### 5. Not done (open items)

- Dev split / `test_v2`, hard negatives, unanswerable rows, RAG split by document group, real multimodal fixtures.
- ONNX router training script is not in the repo; `requirements.txt` is unpinned; CORS defaults to `*`; no media size cap.

---

## Phase 5 — Production Deployment (`2026-12-06`)

> [!success] Gate Status: PASS
> Backend on **AWS EC2** `t3.medium` (Ubuntu 24.04, `ap-southeast-2`) behind Caddy automatic HTTPS at
> `https://16-178-140-247.sslip.io`; UI on **Cloudflare Pages** at `https://neuroroute.pages.dev`.

### 1. Artifacts
- `deploy/Dockerfile`: `python:3.13-slim`, pinned `backend/requirements.lock`, embedding model baked into the image (no cold download), non-root user, `/v1/health` healthcheck.
- `deploy/entrypoint.sh`: rewrites only `cache.sqlite_path` and `rag.qdrant_path` to the `neuroroute-state` volume (cache, bandit, traces and Qdrant index survive rebuilds).
- `deploy/docker-compose.yml` (`api` + `caddy:2`), `deploy/Caddyfile` (`flush_interval -1` for SSE, 12 MB request cap), `.dockerignore`, `.gitattributes`.
- Run: `docker compose --env-file .env -f deploy/docker-compose.yml up -d --build` (`--env-file` is required; Compose otherwise reads `deploy/.env`).

### 2. Issues hit and fixed
- Compose could not see `NEUROROUTE_DOMAIN`: `.env` is resolved next to the compose file → documented `--env-file .env`.
- Caddy restart loop: `unrecognized response matcher not` in the `encode` block → compression removed (it would also buffer SSE).

### 3. Verification (live, 2026-12-06)
- `docker compose ps`: `api` **healthy**, `caddy` up on 80/443; image build 91 s on the instance.
- `GET /v1/health`: `status ok`, `onnx_available true`, providers `groq, google_ai_studio, nvidia_nim`.
- Math: `Solve 2**x = 128 for real x` → `7`, path `router:guard → math_tool`, served by `local_sandbox/sympy_ast`, pre-router 0.08 ms.
- Factual (from the Pages UI in a browser): routed `tier_2_mid` (`openai/gpt-oss-120b`, Groq), gate PASS, SSE events `route_decision, node_start, node_complete, gate_check, token_delta, final_result` all received.
- RAG: Lumora-7 brightness/runtime → path `router:semantic → crag_rag → tier_2_mid`, CRAG `Correct`, `grounded true`, answer `1,450 nits` / `2.2 hours` (matches gold).
- Pages bundle contains the API URL; `/benchmark.json` served (live report); CORS preflight from `https://neuroroute.pages.dev` → 200.
- CORS locked: `CORS_ALLOW_ORIGINS=https://neuroroute.pages.dev,http://localhost:3000`; preflight from the Pages origin returns that origin, a foreign origin is rejected (400).

### 4. Console polish (2026-12-06, after deploy)
- Answers render the Markdown subset models emit (paragraphs, headings, lists, tables, `**bold**`, `` `code` ``) as React elements via `frontend/src/components/AnswerText.tsx`; no HTML injection.
- Route panel: long domain values truncate instead of overlapping; DAG node labels shortened so none are clipped; pre-router latency no longer coloured as a pass state.
- Health badge shows `CONNECTING` until the first `/v1/health` reply instead of a false `OFFLINE`.
- Plainer panel and control names (`Answer`, `Event log`, `Run query`, `Examples`, …).
- Verified: `tsc` 0, `eslint` 0, `next build` static export OK; checked in a browser against the live API at 1440×900 and 375 px (no horizontal overflow, no console errors).

### 5. Design pass (2026-12-06)
- One amber accent ("lamp" dot, `.lamp` in `globals.css`) for selected preset, online badge and running node; off-white primary button; cyan removed from chrome; green/red only for pass/fail text.
- Route strip at the top of "Execution graph" (`RouteStrip` in `DagTracePanel.tsx`): Router → nodes that ran with per-stop latency; cache hits show Semantic cache → cached path.
- Idle nodes no longer show `[IDLE]`; consecutive `token_delta` log rows collapse; single-colour domain chart; API URL removed from header; 4–6 px radii, 4px spacing grid, weights 400/500.
- `docs/Design.md` updated to match (palette roles, view names, benchmark table).
- Verified: `tsc` 0, `eslint` 0, `next build` OK; in browser at 1440×900 against the live API, a fresh math query drew Router 0.36 ms → SymPy sandbox 191.6 ms, and a cached Multi-Hop RAG query rendered.

### 6. Hallmark Cobalt redesign (2026-12-06)
- Console restyled with the Hallmark skill, theme Cobalt (by request), app-screen scope: light paper, hairlines, Familjen Grotesk + IBM Plex Sans + JetBrains Mono, keycap buttons, cut-corner panels, graphite event log, one cobalt accent. Replaces the dark amber look from section 5.
- New `frontend/src/app/tokens.css` and `base.css` (Hallmark scaffold); `globals.css` carries the stamp, keycap/tray/cut/graphite rules. All 262 hex literals in components replaced with token variables.
- Route strip is now a ruler (hairline, notched tick per hop, latency in display type). Labels moved to sentence case; middle-dot strings and decorative dots removed.
- Verified: `tsc` 0, `eslint` 0, `next build` OK; `sloplint --scope app --kept`: before 265 FAIL / 2 REFLEX, after 0 FAIL / 0 REFLEX / 0 WARN, handlers 14/14 kept. Browser against the live API at 1280×800 (no overflow, fonts load), Telemetry and Benchmark views, and 375 px mobile.

### 7. Keycaps, hero and footer (2026-12-06)
- Every button is a raised keycap (3px bottom edge, lifts on hover, sinks on press); preset and view trays hold raised keys with the chosen one pressed in; the file picker button uses the same key.
- New hero (`components/HeroSection.tsx`): "Queries in, routed answers out.", two keys (Run a query scrolls to the console and focuses the query box; See the benchmark opens that view), a working curl command for `/v1/infer` with Copy, and an animated ASCII field (`lib/asciiField.ts`) of queries converging on the pre-router and leaving as named routes; ~30 fps, pauses off screen, one still frame under reduced motion.
- New footer (`components/SiteFooter.tsx`): wordmark, one sentence, links (console, telemetry, benchmark, GitHub), © 2026 Kishan Singh, and a large animated ASCII "Neuro / Route" mast.
- Header is sticky (72px); the console fills one screen below it.
- Verified: `tsc` 0, `eslint` 0, `next build` OK; `sloplint --scope app --kept` 0 FAIL / 0 REFLEX, 46a dismissed on the record (84.4% / 71% are the published full_neuroroute results), handlers 14/14 kept; browser at 1440×900 (hero keys scroll and focus, live math query answered 64) and 375 px (no overflow).

### 8. Header, hero motion, Enter to run (2026-12-06)
- Header: dashed cobalt mark + wordmark (links to top), status kept (Online, ONNX router, max hops); "SNH-AI-02" removed; contents aligned to the 1440px container.
- Hero field rewritten (`lib/heroField.ts`): five query ribbons span the full width (raw ASCII left of the pre-router gate, braille to the right edge); query packets turn into their route name at the gate; on the tier_2_mid lane a low-margin answer sends an `escalate` packet back right to left to the gate, which re-routes it out as tier_3_frontier; a faint background drift moves right to left; the pointer bends and brightens ribbons within ~190px (eased). Glyphs are blitted from a pre-rendered atlas; ~30 fps, paused off screen, still frame under reduced motion.
- Footer copyright line removed.
- Query box: Enter runs the query, Shift+Enter inserts a new line (IME composition respected); a keycap hint sits under the box.
- Verified: `tsc` 0, `eslint` 0, `next build` OK, `sloplint --scope app --kept` 0 FAIL / 0 REFLEX (46a dismissed on the record), handlers 14/14; browser: pointer bends the field, no long tasks over 3 s, Shift+Enter kept a newline and Enter ran a live query (Router 215 ms, Tier 2 400 ms), no © text on the page, 375 px with no overflow.

### 9. Responsive pass, chat composer, comparison dashboards (2026-12-06)
- Responsive foundation: fluid `clamp()` gutters, gaps, panel padding and display type; `.shell` container with safe-area insets; container queries for the header, composer, trace area and dashboards; `--header-h` measured by a ResizeObserver and used by `scroll-padding-top` and sticky filter bars; 44px touch targets on coarse pointers; hover lifts only on hover-capable pointers; `viewport-fit=cover`.
- Header: dashed cobalt mark removed; wordmark, status and view tabs only; the presets moved into the composer. Tabs drop to a full row of three under 43rem, and the status right-aligns beside the wordmark.
- Console: the left query pane became a centred composer card (attachment chip tray, auto-growing textarea, preset select, Attach, Run/Stop/Retry) with example keys below; the Enter / Shift+Enter hint was removed (behaviour unchanged). The trace sits below in a paper band; the page now scrolls naturally instead of a fixed 100dvh workbench.
- Benchmark and Telemetry rebuilt as comparison dashboards (`components/DashboardParts.tsx`: tiles, deltas, mini columns, sparklines, bar lists, panels, select keys). Recharts is no longer imported by the app (the dependency is left in `package.json`). `MetricsResponse` gained the optional `provider_breakdown` the API already returns. The hardcoded "pre-router <15 ms" target was dropped from the UI (targets live in backend config).
- Verified: `npx tsc --noEmit` 0, `npx eslint src` 0, `next build` OK; `sloplint --scope app --kept` 0 FAIL / 0 REFLEX / 0 WARN, handlers 10/14 with 4 dropped on the record (preset tray and the old `switchView` tab handlers, replaced by the preset select and `showView`), 46a dismissed. Browser: 0px horizontal overflow at 320, 360, 375, 390, 414, 600, 768, 812x375, 1024, 1280 and 1440; composer toolbar stays on one row from 320px up; header 94-96px on phones (123px at 320), about 66px from about 768px up; tiles 1/2/4 (benchmark) and 1/2/3 (telemetry) across with full rows; at 375px the Math example key plus Enter ran a live query (cache hit, answer 64, route ruler drawn) and Shift+Enter kept a newline; the sticky filter bar sits flush under the header.

### 10. Answer first, preset behaviour (2026-12-06)
- Preset check: the budget preset never switches by itself. The backend uses the request's `preset` as sent (`InferRequest.preset`, default `balanced`); the frontend changes it only when the user picks it in the select or clicks an example key (Factual QA and Math set Edge / Low-Latency, Multi-Hop RAG sets Balanced, Multimodal sets High-Assurance). A typed query keeps the current preset. What the router does choose per query is the domain, route, tier and model.
- Trace order is now: failover/error banners, Answer, Execution graph (route ruler, nodes), Route decision, Event log; the gate, cost, bandit and backend column is unchanged. Composer padding scales with viewport height (`min(vw, svh)` clamps). On Run, if the answer card starts below 60% of the viewport (phones, short laptops) it scrolls up under the header; on taller screens nothing moves.
- Verified: `npx tsc --noEmit` 0, `npm run lint` 0, `next build` OK, sloplint 0 FAIL / 0 WARN (handlers 10/14, 4 on record), backend `pytest backend/tests` 111 passed. Browser: answer card top at 485-522px with the composer in view at 1280x720 to 1920x1080; live runs at 375x812 (answer scrolled from 683px to 106px, "A queue operates in FIFO order") and 1280x720 (scrolled to 74px, answer 64); 0px horizontal overflow at 320, 375, 812x375, 1280, 1366, 1440 and 1920 across Console, Benchmark and Telemetry.

- Page title shortened to "NeuroRoute" (`frontend/src/app/layout.tsx` metadata); verified `tsc` 0, `npm run lint` 0, `next build` OK, `out/index.html` has `<title>NeuroRoute</title>`, preview tab reads "NeuroRoute".

## Phase 6 — Production Hardening from the Dec-5 Audit (`2026-12-06`)
- **Verifier verdict is a gate signal.** `CrossModelVerifier.verify` now returns `verdict` (`PASS`, `REVISE` or `UNPARSED`) and keeps the draft as `final_answer`; the verifier's `revised_answer` is recorded but never served, because nothing checks it. Output with no usable JSON verdict is `UNPARSED`, no longer an implicit pass. `MultiSignalConfidenceGate.evaluate(verifier_verdict=...)` fails hop 2 on `REVISE` (an `UNPARSED` verdict is not evidence against the answer); `GateSignals` and `ConfidenceGateResult` carry `verifier_verdict`; the verifier node reports `failed` on `REVISE`. Published benchmark accuracy is unaffected (the verifier only runs for multimodal on the balanced preset, and multimodal is excluded from accuracy).
- **Audio failover transcribes.** The audio branch sends `TRANSCRIBE_INSTRUCTION` instead of the user's question. Whisper ignores chat messages, but the Gemini failover read the question and answered it, so the next step received an unverified answer instead of a transcript.
- **Per-model circuit breaker** in `ProviderGateway`: after `breaker_failure_threshold` (3) consecutive transient failures (429 / 5xx / timeout, counted after retries) a model is skipped for `breaker_cooldown_seconds` (30 s) and requests go straight to its failover chain; the skip is recorded as an `Attempt` with `breaker_open=True`. After the cooldown one probe goes through; success closes the circuit, failure reopens it. Auth/config/parse errors never trip it. Open circuits in the failover chain are skipped unless they are the last candidate. State is exposed as `circuit_breakers` in `/v1/metrics`. Both values are per provider in `backend/config.json`.
- **Request size caps.** `/v1/infer` returns 413 `QUERY_TOO_LONG` over `service.max_query_chars` (4000) and 413 `MEDIA_TOO_LARGE` over `service.max_media_bytes` (10 MiB, computed from the base64 length without decoding), before any DAG work.
- **Calibration guard follows the config.** `fit_calibration` refuses the resolved `dataset.test_path` under any spelling, as well as any `test*.jsonl`; it used to check the file name only.
- Verified: `./.venv/Scripts/python.exe -m pytest backend/tests -q` → **120 passed** (111 before + 9 new in `backend/tests/test_hardening.py`: verifier UNPARSED / REVISE / PASS, gate REVISE vs UNPARSED, audio failover sends the transcribe instruction and not the question, breaker opens after 3 failures, skips the primary, closes on a successful probe after the cooldown, ignores 401s, 413 for both caps, calibration refuses a renamed held-out file and a `test*.jsonl` copy). No eval rows were used as test inputs.
- Deploy: the live API needs `git pull` and `docker compose --env-file .env -f deploy/docker-compose.yml up -d --build` on EC2 to pick this up.
