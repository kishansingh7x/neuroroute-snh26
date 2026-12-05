---
title: Execution Phases & Verification Gates
aliases:
  - Phases
  - Roadmap
tags:
  - neuroroute
  - phases
  - plan
phase: Phase 4
status: done
gate: Phase 4 PASS (111/111 backend pytest, gold audit 0 problems, live 5-config benchmark published in Benchmarks.md)
updated: 2026-12-06
---

# NeuroRoute Execution Plan (Dec 2–6, 2026)

> [!info] Tracking
> Live deliverable status is tracked in [[Build-Tracker.base|Build-Tracker]]. All code work follows [[Rules]] and [[Architecture]]. `docs/Memory.md` is created in **Phase 1** once real code and test outputs exist.

## Timeline Overview

- **Phase 1 (Dec 3 Morning):** Core Gateway, Telemetry, Zero-LLM Pre-Router & `docs/Memory.md`
- **Phase 2 (Dec 3 Afternoon–Night):** 6-Component DAG, CRAG + SymPy Sandbox, Multimodal & Confidence Gate
- **Parallel Track (Dec 3–4):** DGX A100 ONNX Complexity Classifier Training & Calibration
- **Phase 3 (Dec 4):** Next.js Live DAG Observability Console (`unslop-anything` compliant)
- **Phase 4 (Dec 5):** 160-Query Stratified Eval, 6-Policy Benchmark & Ablation Study
- **Phase 5 (Dec 5 Night–Dec 6):** AWS EC2 (`t3.medium`) + Cloudflare Pages Deployment & Final Demo Prep

---

## Phase 1: Core Gateway, Pre-Router & Telemetry

- **Deliverables:**
  - `backend/config.json`, `.env.example`, `backend/app/config.py`, `backend/app/schemas.py`
  - `backend/app/gateway/providers.py` (Groq Cloud + Google AI Studio + NVIDIA NIM; transient-only cross-provider failover)
  - `backend/app/gateway/cache.py` (SQLite prompt-hash + category-aware semantic cache in `backend/data/traces.db`)
  - `backend/app/telemetry/otel.py` (OTel GenAI spans persisted to SQLite)
  - `backend/app/router/guards.py` (regex/AST/MIME) & `backend/app/router/semantic.py` (`semantic-router[fastembed]`)
  - `backend/app/router/onnx_clf.py` (automatic fallback to semantic embeddings when `router_model.onnx` is absent)
  - Create `docs/Memory.md` recording verified test results and initial latency measurements.
- **Exit Verification Gate:**
  - `pytest` passes for schema validation, provider failover mock/live test, cache hit/miss, and pre-router latency measured on CPU (`<15 ms` design target; 18.8 ms p50 in the live run).

## Phase 2: 6-Component DAG, Confidence Gate & Bandit

- **Deliverables:**
  - `backend/app/dag/crag.py` (embedded Qdrant `backend/data/qdrant_db` + `backend/data/corpus.jsonl` + CRAG grader: `Correct`, `Incorrect`, `Ambiguous`)
  - `backend/app/dag/math_tool.py` (sandboxed SymPy/AST evaluator—zero raw `eval()`/`exec()`)
  - `backend/app/dag/multimodal.py` (`whisper-large-v3-turbo` audio + Google AI Studio vision)
  - `backend/app/dag/verifier.py` (cross-model verifier)
  - `backend/app/dag/gate.py` (multi-signal confidence gate) & `backend/app/dag/executor.py` (`max_hops = 2`, SSE streamer)
  - `backend/app/router/bandit.py` (LinUCB / Thompson Sampling optimizing `Score = lambda * quality_reward - normalized_cost`)
  - `POST /v1/infer` wired with presets (`Edge / Low-Latency`, `Balanced`, `High-Assurance`).
- **Exit Verification Gate:**
  - End-to-end `POST /v1/infer` SSE test passes across all 4 query domains, verifying `max_hops <= 2`, SymPy sandbox rejection of unsafe AST nodes, and CRAG grading.

## Parallel Track: DGX A100 ONNX Router Training

- **Deliverables:**
  - `eval/calibration.jsonl` (40 queries: 10/domain) and `eval/test.jsonl` (120 queries: 30/domain, locked)
  - `eval/train_router_a100.py` trained strictly on non-test / calibration splits
  - Exported `backend/models/router_model.onnx` loaded with `onnxruntime` CPU inference (experimental; training script not in repo)
- **Exit Verification Gate:**
  - Clean fallback behavior when `.onnx` is temporarily moved aside.

## Phase 3: Next.js Live DAG Debugger UI

- **Status:** `done` (static export `frontend/out/`, `tsc`/`eslint` clean, `0` `unslop-anything` detector findings; live responsive browser screenshot sweep deferred to Phase 5 live smoke check).
- **Deliverables:**
  - `frontend/` static Next.js (`output: 'export'`), TypeScript, Tailwind CSS, Recharts, configured strictly via `NEXT_PUBLIC_API_BASE_URL` (`frontend/.env.example`)
  - Precision observability console adhering strictly to [[Design]] (`unslop-anything` tokens, tabular monospace metrics, zero AI slop)
  - Live SSE DAG trace inspector (`ConsoleApp.tsx`, `DagTracePanel.tsx`, `TelemetryInspector.tsx`), preset switcher (`edge_low_latency`, `balanced`, `high_assurance`), 4-domain calibration prompts, base64 `MediaAttachment` upload, and `SystemDashboard.tsx` (active providers, cache hit rate, latency breakdown, frontier baseline cost savings, domain routing distribution, LinUCB bandit weights/rewards, and recent OTel spans)
- **Exit Verification Gate:**
  - `npm run typecheck`, `npm run lint`, and `npm run build` produce static `frontend/out/` cleanly with zero TypeScript/ESLint errors; `unslop-anything` detector reports `0` findings; backend `pytest` passes `13/13`.

## Phase 4: Stratified Benchmark & Ablation

- **Status:** `done` (2026-12-06). `111/111` backend tests; live 5-config benchmark re-run with the strict graders and published in [[Benchmarks]] (`full_neuroroute` 84.44% vs baseline 61.11% at −71% cost; evidence in [[Memory]] Phase 4 §4). The 2026-12-04 numbers came from a grader that accepted wrong answers (see [[Audit-2026-12-05]] §2.1) and are withdrawn.
- **Delivered (as built):**
  - `eval/run_benchmark.py` — 5-configuration ablation on the held-out 120-query `eval/test.jsonl`: `always_large_baseline`, `always_large_with_tools`, `router_only`, `router_plus_tools`, `full_neuroroute` (+ an exact-repeat workload that measures the cache separately).
  - `eval/graders.py` strict graders; multimodal rows (synthetic fixtures, no objective gold) are reported as *not graded*.
  - Per-query `outcomes_<config>.jsonl`, provenance (git SHA, SHA-256 of config/test/calibration/corpus, models), 95% bootstrap CIs, `--no-failover` strict mode; mock runs go to `eval/results/mock/` and can never publish `docs/Benchmarks.md`.
  - `eval/check_gold.py` + `eval/locks.json` gold audit and dataset lock.
  - Console **Benchmark** view reading `frontend/public/benchmark.json` (written only by a live run with `--publish-ui`).
- **Planned but not built (stated honestly):** 6-policy comparison incl. `Random-Router`, Semantic-vs-ONNX router ablation, `Gap@Oracle`, a separate dev split / `test_v2`, hard-negative and unanswerable rows, RAG split by document group, real multimodal fixtures.
- **Exit Verification Gate:**
  - `pytest backend/tests` green, `python -m eval.check_gold` reports `0 problem(s)`, and `python -m eval.run_benchmark --mode live --no-failover --publish-md docs/Benchmarks.md --publish-ui frontend/public/benchmark.json` completes with `errors=0` for every configuration.

## Phase 5: Production Deployment (AWS EC2 + Cloudflare Pages)

- **Deliverables:**
  - `deploy/Dockerfile`, `deploy/docker-compose.yml`, `deploy/Caddyfile`
  - Backend running on **AWS EC2 (`t3.medium`, Ubuntu 24.04)** with persistent local SSD volumes for `backend/data/qdrant_db`, `backend/models/router_model.onnx`, and `backend/data/traces.db`
  - Frontend deployed on **Cloudflare Pages** (`kishansingh7x/neuroroute-snh26`) pointing `NEXT_PUBLIC_API_URL` to the EC2 HTTPS Caddy endpoint.
- **Exit Verification Gate:**
  - Live HTTPS `POST /v1/infer` SSE stream verified end-to-end from the Cloudflare Pages domain across all 3 demo scenarios with zero cold starts.
