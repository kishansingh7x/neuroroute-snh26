---
title: Product Requirements Document (PRD)
aliases:
  - PRD
  - SNH-AI-02 Requirements
tags:
  - neuroroute
  - prd
  - snh-ai-02
phase: Phase 0
status: done
gate: Knowledge base specs encoded and cross-linked
updated: 2026-12-03
---

# NeuroRoute Inference Engine (SNH-AI-02) — PRD

> [!info] Context
> Target problem statement: **SNH-AI-02 (Self-Optimizing AI Inference Architecture)** for the SpectoV National Hackathon 2026 (Dec 2–6, 2026, AI Track). Related specs: [[Architecture]], [[Rules]], [[Phases]], [[Design]], [[System-DAG.canvas|System-DAG]].

## 1. Problem Statement

Single-model inference stacks force a fixed trade-off: small models fail on multi-hop reasoning, symbolic math, and multimodal verification, while frontier models waste latency and token budget on trivial queries. NeuroRoute replaces static single-LLM routing with a **6-component dynamic execution DAG** driven by a zero-LLM pre-router (`<15 ms` design target; measured p50 18.8 ms, see [[Benchmarks]]), multi-signal confidence gating, bounded escalation (`max_hops = 2`), and an online contextual bandit that adapts routing policies from verified execution outcomes.

## 2. Target Users & Evaluators

| Stakeholder | Primary Need | Key Interface |
|---|---|---|
| **SNH-26 Judges (AI Track)** | Verifiable `PerfGain`, `CostSave`, `Gap@Oracle`, exact token accounting across 3 scenarios, live non-mocked DAG execution | Benchmark CLI report + Next.js DAG debugger |
| **Wearable / Edge Client (AR glasses)** | Sub-500 ms multimodal (vision/audio) & factual responses under tight latency budgets | `POST /v1/infer` (`Edge / Low-Latency` preset) |
| **Platform Engineers / Operators** | Inspectable per-hop routing rationale, OTel GenAI spans, cross-provider failover, zero cold-start deployment | Telemetry inspector + `backend/data/traces.db` |

### SNH-AI-02 Judging Rubric Alignment

| Criterion | Weight | Architectural Anchor |
|---|---|---|
| Technical Implementation | 25% | 6-component DAG, ONNX + semantic pre-router, CRAG, sandboxed SymPy, SQLite/OTel traces |
| Innovation | 20% | Zero-LLM hybrid routing (`<15 ms` design target), multi-signal gate, LinUCB/Thompson online bandit |
| Problem Solving / Impact | 20% | Quantified `CostSave` & `PerfGain` over static baselines across 120 held-out test queries |
| User Experience | 15% | Real-time SSE DAG trace console ([[Design]]), wearable-aware budget presets |
| Scalability | 10% | Persistent EC2 SSD Qdrant/SQLite/ONNX + Cloudflare Pages static edge UI + provider failover |
| Presentation / Demo | 10% | Live end-to-end 3-scenario walkthrough with exact token and latency telemetry |

## 3. Functional Requirements

### FR-1: 6-Component Dynamic Execution DAG
Exceeds the 3-component minimum with six distinct, composable execution nodes:
1. **Tier 1 Small LLM:** Fast path via Groq `openai/gpt-oss-20b` (failover: Google AI Studio `gemini-3.5-flash-lite`).
2. **Tier 2 Mid LLM:** Balanced reasoning via Groq `qwen/qwen3.8-27b` (failover: Google AI Studio `gemini-3.8-flash`).
3. **Tier 3 Frontier Reasoning LLM:** Escalation / high-assurance reasoning path via Groq `openai/gpt-oss-120b` (failover: Google AI Studio `gemini-3.8-flash`), configured via `backend/config.json`.
4. **Hybrid Qdrant + Corrective RAG (CRAG) Grader:** Embedded Qdrant (`backend/data/qdrant_db`) indexed over `backend/data/corpus.jsonl` with CRAG chunk relevance grading (`Correct`, `Incorrect`, `Ambiguous`).
5. **Sandboxed SymPy / AST Math Evaluator:** Deterministic symbolic and numeric math execution without raw `eval()` or `exec()`.
6. **Multimodal Vision/Audio Handler + Cross-Model Verifier:** Audio transcription via Groq `whisper-large-v3-turbo`, vision handling via Google AI Studio `gemini-3.8-flash`, and cross-model output verification for high-risk paths.

### FR-2: Zero-LLM Pre-Router (`<15 ms` design target)
- **Stage A — Deterministic Guards (`<2 ms` target):** Regex, AST structure checks, and MIME type inspection (audio/image/math/trivial patterns).
- **Stage B — Semantic + Learned Routing:** Aurelio Labs `semantic-router[fastembed]` (`BAAI/bge-small-en-v1.5` + BM25) paired with an optional ONNX complexity classifier (**experimental, not evaluated**: its training script and data are not in the repo; the semantic router is the evaluated path) (`backend/models/router_model.onnx`, CPU inference via `onnxruntime`).
- **Graceful Fallback:** If `backend/models/router_model.onnx` is absent on disk, the router automatically falls back to `semantic-router` embeddings without failing startup.
- **Strict Calibration Isolation:** Router thresholds and `.fit()` calibration run strictly on `eval/calibration.jsonl`—never on route utterances or `eval/test.jsonl`.

### FR-3: Multi-Signal Confidence Gate & Bounded Escalation
- Never relies on LLM self-reported confidence alone.
- Evaluates four signals: deterministic tool exit status, Pydantic v2 schema validity, CRAG relevance grade (`Correct`, `Incorrect`, `Ambiguous`), and calibrated pre-router probability margins.
- Enforces `max_hops = 2` to bound tail latency and prevent unbounded escalation loops.

### FR-4: Online Self-Optimization Loop
- Contextual bandit (`LinUCB` / `Thompson Sampling`) optimizing:
  $$
  \text{Score} = \lambda \cdot \text{quality\_reward} - \text{normalized\_cost}
  $$
- Updates route weights live from verified post-execution outcomes and persists state for inspection.

### FR-5: Category-Aware Semantic Cache & Multi-Provider Gateway
- Prompt-hash replay cache and telemetry stored in SQLite (`backend/data/traces.db`) plus category-aware semantic cache matching.
- Emits OpenTelemetry GenAI spans (`gen_ai.request.model`, input/output tokens, `latency_ms`, `cost_usd`).
- Automatic cross-provider failover between **Groq Cloud** (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `whisper-large-v3-turbo`) and **Google AI Studio** (`gemini-3.8-flash`, `gemini-3.5-flash-lite`).

### FR-6: Budget & Wearable-Aware Presets
- **`Edge / Low-Latency`:** ~120–500 ms target profile tuned for AR/smart glasses (e.g., AR smart glasses) handling vision/audio and fast queries.
- **`Balanced`:** ~600 ms target profile combining Hybrid RAG + Tier 2 Mid LLM.
- **`High-Assurance`:** ~2.5 s target profile enabling Tier 3 reasoning + cross-model verification.

## 4. Quantitative Targets & Benchmark Protocol

- **Pre-Router Overhead:** design target `<15 ms` total (`<2 ms` guards, `<8 ms` ONNX). Not met on the dev laptop: measured p50 18.8 ms, see [[Benchmarks]].
- **Stratified Evaluation Dataset (160 queries, 40/domain):**
  - 40 Easy Factual QA
  - 40 Multi-Hop Document RAG (grounded in `backend/data/corpus.jsonl`)
  - 40 Math / Symbolic Tool queries
  - 40 High-Risk / Multimodal (image & audio) queries
- **Deterministic Split:** `eval/calibration.jsonl` (40 queries: 10/domain) vs. `eval/test.jsonl` (120 queries: 30/domain, untouched until final benchmark).
- **Evaluated Policies:** `Always-Small`, `Always-Mid`, `Always-Frontier`, `Random-Router`, `NeuroRoute-Static`, `NeuroRoute-Adaptive`.
- **Ablation:** `Semantic-Router` vs. `A100-ONNX-Router`.
- **Reported Metrics:** `PerfGain`, `CostSave`, `Gap@Oracle`, P50/P95 latency, escalation rate, and exact input/output tokens across 3 representative scenarios (SNH'26 AI Track PPT checklist).

## 5. Non-Goals

- Training or fine-tuning base foundation LLMs (the only trained artifact is the optional, experimental ONNX complexity classifier).
- Multi-tenant SaaS billing, user authentication, or third-party OAuth portals.
- Unbounded agentic loops (`max_hops > 2` is explicitly disallowed).
- Hardcoded prompt-to-answer lookup tables or benchmark overfitting on `eval/test.jsonl`.
