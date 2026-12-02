---
title: System Architecture
aliases:
  - Architecture
  - NeuroRoute Architecture
tags:
  - neuroroute
  - architecture
  - dag
phase: Phase 0
status: done
gate: Repository layout, DAG stages, and API/SSE contracts defined
updated: 2026-12-03
---

# NeuroRoute Inference Engine — System Architecture

> [!note] Cross-References
> Requirements: [[PRD]] · Governance: [[Rules]] · Execution plan: [[Phases]] · UI spec: [[Design]] · Visual flow: [[System-DAG.canvas|System-DAG]].

## 1. End-to-End 6-Stage Request Flow

1. **Ingress & Cache Lookup (`POST /v1/infer`):**
   - Validates payload via Pydantic v2 (`query`, `preset`, optional `media` MIME/base64, `session_id`, `stream`).
   - Checks SQLite prompt-hash replay cache (`backend/data/traces.db`) and category-aware semantic cache. Cache hits return immediately with `cache_hit: true` and emit an OTel span.
2. **Zero-LLM Pre-Router (`<15 ms`):**
   - **Deterministic Guards (`<2 ms`):** Regex/AST math detection, MIME inspection for image/audio payloads, and trivial-pattern guards.
   - **Complexity & Domain Scoring:** Aurelio Labs `semantic-router[fastembed]` (`BAAI/bge-small-en-v1.5` + BM25) combined with `backend/models/router_model.onnx` (`onnxruntime` CPU `<8 ms`). Automatically degrades to `semantic-router` embeddings if `.onnx` is missing.
3. **Contextual Bandit Policy Selection:**
   - LinUCB / Thompson Sampling selects the initial execution arm conditioned on query features, complexity score, and preset $\lambda$ (`Score = lambda * quality_reward - normalized_cost`).
4. **Conditional DAG Execution Branches (6 Components):**
   - **SymPy/AST Math Evaluator:** Sandboxed AST parsing + `sympy` symbolic/numeric execution.
   - **Hybrid Qdrant + CRAG Branch:** Dense + sparse retrieval from embedded Qdrant (`backend/data/qdrant_db`, `corpus.jsonl`) followed by CRAG chunk grading (`Correct`, `Incorrect`, `Ambiguous`).
   - **Multimodal Handler:** Audio via Groq `whisper-large-v3-turbo`; image/vision via Google AI Studio `gemini-3.8-flash`.
   - **LLM Tiers (`1 -> 2 -> 3`):** Executed through the resilient multi-provider gateway (Groq Cloud primary for `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `whisper-large-v3-turbo`; Google AI Studio `gemini-3.5-flash-lite` for Tier 1 failover and `gemini-3.8-flash` for Tier 2/3 failover and vision).
5. **Multi-Signal Confidence Gate & Bounded Escalation (`max_hops = 2`):**
   - Aggregates tool exit code, Pydantic v2 schema validity, CRAG grade, and router probability margin.
   - If gate fails and `hop < max_hops`, escalates to the next tier or triggers the Cross-Model Verifier (`High-Assurance` or high-risk paths).
6. **Telemetry, Bandit Update & Response Emission:**
   - Records OpenTelemetry GenAI spans (`gen_ai.request.model`, `input_tokens`, `output_tokens`, `latency_ms`, `cost_usd`) to `backend/data/traces.db`.
   - Updates contextual bandit weights from verified outcome signals and closes the SSE stream.

## 2. Repository Folder Tree

```text
neuroroute-snh26/
├── AGENTS.md
├── .env.example
├── .gitignore
├── docs/
│   ├── PRD.md
│   ├── Architecture.md
│   ├── Rules.md
│   ├── Phases.md
│   ├── Design.md
│   ├── Memory.md                  # Created in Phase 1 after first live code/test evidence
│   ├── System-DAG.canvas
│   └── Build-Tracker.base
├── backend/
│   ├── config.json                # All model IDs, per-1M-token pricing, timeouts, preset lambdas
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                # FastAPI app, lifespan, /v1/infer, /v1/metrics, /v1/health
│   │   ├── config.py              # Typed loader for backend/config.json + .env
│   │   ├── schemas.py             # Pydantic v2 request/response/SSE models
│   │   ├── router/
│   │   │   ├── guards.py          # <2 ms regex/AST/MIME deterministic guards
│   │   │   ├── semantic.py        # semantic-router[fastembed] (bge-small-en-v1.5 + BM25)
│   │   │   ├── onnx_clf.py        # onnxruntime wrapper with graceful fallback
│   │   │   └── bandit.py          # LinUCB / Thompson Sampling online policy optimizer
│   │   ├── dag/
│   │   │   ├── executor.py        # Bounded DAG orchestrator (max_hops = 2) + SSE emitter
│   │   │   ├── gate.py            # Multi-signal confidence gate
│   │   │   ├── crag.py            # Embedded Qdrant hybrid search + CRAG grader
│   │   │   ├── math_tool.py       # Sandboxed SymPy/AST evaluator
│   │   │   ├── multimodal.py      # Whisper audio + Vision handler
│   │   │   └── verifier.py        # Cross-model verifier
│   │   ├── gateway/
│   │   │   ├── providers.py       # Groq Cloud + Google AI Studio client + auto failover
│   │   │   └── cache.py           # SQLite prompt-hash + category-aware semantic cache
│   │   └── telemetry/
│   │       └── otel.py            # OpenTelemetry GenAI spans -> SQLite traces.db
│   ├── models/
│   │   └── router_model.onnx      # DGX A100-trained complexity classifier (optional at runtime)
│   ├── data/
│   │   ├── corpus.jsonl           # RAG knowledge corpus
│   │   ├── qdrant_db/             # Persistent embedded Qdrant storage
│   │   └── traces.db              # SQLite telemetry, cache, and bandit state
│   └── tests/
├── eval/
│   ├── calibration.jsonl          # 40 queries (10/domain) — router .fit() & warm-start ONLY
│   ├── test.jsonl                 # 120 queries (30/domain) — untouched until final benchmark
│   ├── train_router_a100.py       # DGX A100 ONNX classifier training + export script
│   └── benchmark.py               # 6-policy runner + ONNX vs Semantic ablation
├── frontend/
│   ├── next.config.ts             # output: 'export' for Cloudflare Pages
│   ├── package.json
│   └── src/
└── deploy/
    ├── Dockerfile                 # Multi-stage FastAPI + Uvicorn container
    ├── docker-compose.yml         # Local SSD volume mounts for qdrant_db, models, traces.db
    └── Caddyfile                  # HTTPS reverse proxy on AWS EC2
```

## 3. Tech Stack

| Layer | Technologies | Notes |
|---|---|---|
| **Backend API & Validation** | `FastAPI`, `Uvicorn`, `Pydantic v2` | Async SSE streaming, strict boundary validation |
| **Pre-Router & Embeddings** | `onnxruntime`, `semantic-router[fastembed]` | `BAAI/bge-small-en-v1.5` + BM25, `<15 ms` pre-routing |
| **Vector Store & Retrieval** | `qdrant-client[fastembed]` | Local embedded persistent storage (`backend/data/qdrant_db`) |
| **Symbolic Tooling** | `sympy`, Python `ast` | Sandboxed AST-validated symbolic/numeric evaluation |
| **Observability & Storage** | `opentelemetry-api`, `SQLite` | GenAI spans (`gen_ai.request.model`, tokens, `latency_ms`, `cost_usd`) |
| **Providers** | Groq Cloud SDK/HTTP, Google AI Studio SDK/HTTP | No `litellm==1.82.8` (blacklisted) |
| **Frontend Console** | `Next.js` (`output: 'export'`), `TypeScript`, `Tailwind CSS`, `Recharts` | Static edge export deployed to Cloudflare Pages |

## 4. Production Deployment Topology

```mermaid
flowchart LR
    U[Browser / DefXV Client] -->|HTTPS Static Assets| CF["Cloudflare Pages\n(kishansingh7x/neuroroute-snh26)"]
    U -->|HTTPS + SSE via NEXT_PUBLIC_API_URL| CADDY["Caddy / Nginx Reverse Proxy\nAWS EC2 t3.medium (Ubuntu 24.04)"]
    CADDY --> API["FastAPI + Uvicorn Container"]
    API --> ONNX["backend/models/router_model.onnx\n(Local SSD)"]
    API --> QDRANT["backend/data/qdrant_db\n(Embedded Local SSD)"]
    API --> SQLITE["backend/data/traces.db\n(Local SSD)"]
    API -->|Primary / Failover| GROQ["Groq Cloud"]
    API -->|Failover / Vision / Frontier| GEMINI["Google AI Studio"]
```

- **Zero Cold Starts & Zero Network Hops:** Qdrant, ONNX weights, and SQLite live on the EC2 instance's persistent local SSD volume alongside Uvicorn.
- **Static Edge UI:** Next.js builds statically (`output: 'export'`) and deploys to Cloudflare Pages, communicating directly with the EC2 HTTPS endpoint configured in `NEXT_PUBLIC_API_URL`.

## 5. API & SSE Contract (`POST /v1/infer`)

### Request Schema (`InferRequest`, Pydantic v2)

```json
{
  "query": "string (required, non-empty)",
  "preset": "edge_low_latency | balanced | high_assurance",
  "media": {
    "mime_type": "image/png | image/jpeg | audio/wav | audio/mpeg",
    "data_base64": "string"
  },
  "stream": true,
  "session_id": "string (optional)"
}
```

### SSE Event Sequence (`text/event-stream` when `stream: true`)

| Event Name | Payload Fields | Purpose |
|---|---|---|
| `route_decision` | `trace_id`, `pre_router_ms`, `router_source` (`onnx` \| `semantic` \| `guard`), `complexity_score`, `bandit_arm`, `preset` | Emitted immediately after `<15 ms` pre-router + bandit selection |
| `node_start` | `trace_id`, `hop`, `node_id`, `provider`, `model` | Signals entry into one of the 6 DAG components |
| `node_complete` | `trace_id`, `hop`, `node_id`, `latency_ms`, `status`, `crag_grade` (optional), `tool_exit_code` (optional) | Reports node completion and raw verification signals |
| `gate_check` | `trace_id`, `hop`, `passed`, `signals` (`schema_valid`, `tool_ok`, `crag_grade`, `margin`), `escalate_to` (nullable) | Multi-signal confidence gate verdict (`max_hops = 2`) |
| `token_delta` | `trace_id`, `delta` | Incremental answer stream from the winning tier |
| `final_result` | `InferResponse` JSON (see below) | Terminal event closing the stream |
| `error` | `trace_id`, `code`, `message`, `failover_attempted` | Structured error when all providers fail |

### Final JSON Response Schema (`InferResponse`, used for `stream: false` and `final_result`)

```json
{
  "trace_id": "uuid",
  "answer": "string",
  "preset": "edge_low_latency | balanced | high_assurance",
  "cache_hit": false,
  "hops_used": 1,
  "execution_path": ["guard_or_router", "tier_1_small"],
  "provider_failover": false,
  "confidence_gate": {
    "passed": true,
    "tool_exit_code": null,
    "schema_valid": true,
    "crag_grade": null,
    "router_margin": 0.42
  },
  "telemetry": {
    "gen_ai_request_model": "openai/gpt-oss-20b",
    "provider": "groq",
    "pre_router_ms": 6.4,
    "total_latency_ms": 184.2,
    "input_tokens": 142,
    "output_tokens": 68,
    "cost_usd": 0.000012
  }
}
```
