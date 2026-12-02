---
title: Execution Phases & Verification Gates
aliases:
  - Phases
  - Roadmap
tags:
  - neuroroute
  - phases
  - plan
phase: Phase 2
status: done
gate: Phase 2 verified (13/13 pytest passed in 7.63s; 3-provider NIM failover, 8K TPM pacer, Qdrant CRAG, SymPy AST sandbox, LinUCB bandit, FastAPI SSE/JSON across 4 domains)
updated: 2026-12-03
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
  - `backend/app/gateway/providers.py` (Groq Cloud + Google AI Studio with cross-provider failover)
  - `backend/app/gateway/cache.py` (SQLite prompt-hash + category-aware semantic cache in `backend/data/traces.db`)
  - `backend/app/telemetry/otel.py` (OTel GenAI spans persisted to SQLite)
  - `backend/app/router/guards.py` (`<2 ms` regex/AST/MIME) & `backend/app/router/semantic.py` (`semantic-router[fastembed]`)
  - `backend/app/router/onnx_clf.py` (automatic fallback to semantic embeddings when `router_model.onnx` is absent)
  - Create `docs/Memory.md` recording verified test results and initial latency measurements.
- **Exit Verification Gate:**
  - `pytest` passes for schema validation, provider failover mock/live test, cache hit/miss, and pre-router latency `<15 ms` on CPU.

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
  - Exported `backend/models/router_model.onnx` verified with `onnxruntime` CPU inference (`<8 ms`)
- **Exit Verification Gate:**
  - CPU benchmark confirms `<8 ms` inference for `router_model.onnx` and clean fallback behavior when `.onnx` is temporarily moved aside.

## Phase 3: Next.js Live DAG Debugger UI

- **Deliverables:**
  - `frontend/` static Next.js (`output: 'export'`), TypeScript, Tailwind CSS, Recharts
  - Precision observability console adhering strictly to [[Design]] (`unslop-anything` tokens, tabular monospace metrics, zero AI slop)
  - Live SSE DAG trace inspector, preset switcher (`Edge / Low-Latency`, `Balanced`, `High-Assurance`), multi-signal confidence breakdown, and Recharts Pareto latency/cost view.
- **Exit Verification Gate:**
  - `npm run build` produces static `out/` cleanly with zero TypeScript errors; UI audited via `unslop-anything` checks at 375/768/1280/1920 px.

## Phase 4: Stratified Benchmark & Ablation

- **Deliverables:**
  - `eval/benchmark.py` executing the untouched 120-query `eval/test.jsonl`
  - 6-policy comparison (`Always-Small`, `Always-Mid`, `Always-Frontier`, `Random-Router`, `NeuroRoute-Static`, `NeuroRoute-Adaptive`)
  - Ablation: `Semantic-Router` vs. `A100-ONNX-Router`
  - Exported `PerfGain`, `CostSave`, `Gap@Oracle`, P50/P95 latency, escalation rate, and exact input/output tokens for 3 representative scenarios
  - Results logged in `docs/Memory.md`.
- **Exit Verification Gate:**
  - Zero benchmark errors, verified token accounting against `backend/data/traces.db`, reproducible summary artifacts ready for SNH'26 AI Track PPT.

## Phase 5: Production Deployment (AWS EC2 + Cloudflare Pages)

- **Deliverables:**
  - `deploy/Dockerfile`, `deploy/docker-compose.yml`, `deploy/Caddyfile`
  - Backend running on **AWS EC2 (`t3.medium`, Ubuntu 24.04)** with persistent local SSD volumes for `backend/data/qdrant_db`, `backend/models/router_model.onnx`, and `backend/data/traces.db`
  - Frontend deployed on **Cloudflare Pages** (`kishansingh7x/neuroroute-snh26`) pointing `NEXT_PUBLIC_API_URL` to the EC2 HTTPS Caddy endpoint.
- **Exit Verification Gate:**
  - Live HTTPS `POST /v1/infer` SSE stream verified end-to-end from the Cloudflare Pages domain across all 3 demo scenarios with zero cold starts.
