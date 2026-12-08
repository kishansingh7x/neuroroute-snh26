# NeuroRoute — Self-Optimizing AI Inference Engine

> **Route every prompt to the smallest model—or zero-LLM tool—that can prove its answer.**

[![Live Console](https://img.shields.io/badge/Live_Console-neuroroute.pages.dev-0f766e?style=flat-square&logo=cloudflarepages&logoColor=white)](https://neuroroute.pages.dev)
[![Live API](https://img.shields.io/badge/Live_API-v1%2Fhealth_200_OK-15803d?style=flat-square&logo=fastapi&logoColor=white)](https://16-178-140-247.sslip.io/v1/health)
[![CI](https://img.shields.io/github/actions/workflow/status/kishansingh7x/neuroroute-snh26/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/kishansingh7x/neuroroute-snh26/actions)
[![Tests](https://img.shields.io/badge/pytest-121_passing-2563eb?style=flat-square&logo=pytest&logoColor=white)](#verification--quickstart)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

Built for **SNH'26 · AI Track (`SNH-AI-02`)**, NeuroRoute replaces static "always-frontier" LLM calls with a **3-stage zero-LLM pre-router**, **sandboxed SymPy math offloading**, **Corrective RAG (CRAG)**, a **multi-signal confidence gate (`max_hops = 2`)**, and an online **LinUCB contextual bandit**.

| Cost vs. Frontier Baseline | Median Latency (P50) | Held-Out Accuracy | Zero-LLM Traffic Offload |
| :---: | :---: | :---: | :---: |
| **`-71.0%` to `-72.2%`**<br><sub>`$0.0364` vs `$0.1256` (90 q)</sub> | **`4.0×` faster (`2.1 s`)**<br><sub>vs `8.6 s` baseline (`8.9×` P95)</sub> | **`84.4%` (`86.7%` tool-routed)**<br><sub>vs `61.1%` always-frontier</sub> | **`38.1%` of requests**<br><sub>`<30 ms` E2E at `$0.000000`</sub> |

- **Live Observability Console:** https://neuroroute.pages.dev
- **Live Inference API:** `https://16-178-140-247.sslip.io` (`GET /v1/health`, `GET /v1/metrics`, `POST /v1/infer`)
- **Benchmarks & Security Boundaries:** [docs/Benchmarks.md](docs/Benchmarks.md) · [docs/Security_and_Boundaries.md](docs/Security_and_Boundaries.md)

---

![NeuroRoute Live Observability Console](docs/assets/console-hero.png)

## Try the Live EC2 Engine in 5 Seconds

```bash
python examples/demo_queries.py

curl -s -X POST https://16-178-140-247.sslip.io/v1/infer \
  -H "Content-Type: application/json" \
  -d '{"query": "Solve for x: 3*x + 7 = 28", "preset": "balanced", "stream": false}'
```

---

## Architecture & 3-Stage Routing Cascade

```mermaid
flowchart LR
    Q[Query + media] --> C{SQLite Cache + entity guard}
    C -- hit (0 hops) --> R[Streamed Answer]
    C -- miss --> G[Stage A: Deterministic Guards]
    G -- math --> M[SymPy AST Sandbox $0.00]
    G -- media --> MM[Multimodal Vision / Audio]
    G -- general/RAG --> O[Stage B: CPU ONNX -> Stage C: bge-small + BM25]
    O --> B[LinUCB Bandit -> Tier 1/2/3]
    O -- private-doc --> RAG[Qdrant Hybrid RRF + CRAG]
    RAG --> T1[Groq / Google AI Studio / NVIDIA NIM]
    B --> T1
    M --> V{Confidence Gate max_hops=2}
    MM --> V
    T1 --> V
    V -- pass --> R
    V -- fail --> T1
```

| Subsystem | Implementation | Responsibility |
| :--- | :--- | :--- |
| **3-Stage Pre-Router** (`backend/app/router/`) | Deterministic Guards → CPU ONNX → `SemanticDomainRouter` (`bge-small` + BM25) | Zero-LLM routing (`16.9–20.4 ms` CPU overhead, `<1%` of E2E), fitted on `eval/calibration.jsonl`. |
| **Math Sandbox** (`backend/app/dag/math_tool.py`) | Whitelisted Python `ast` walker + SymPy | Solves algebraic equations locally at `$0.00` with zero `eval`/`exec` and exponent bounds. |
| **Corrective RAG** (`backend/app/dag/crag.py`) | Embedded Qdrant (RRF) + 3-way grader | Grades evidence `Correct`, `Ambiguous`, or `Incorrect` over 30 documents; refuses on `Incorrect`. |
| **Confidence Gate & Bandit** (`gate.py`, `bandit.py`) | Multi-signal verifier + LinUCB policy | Caps execution at `max_hops = 2` and credits reward/cost strictly to the hop-1 tier. |

---

## Empirical Benchmarks (Held-Out Live Ablation)

Evaluated on **90 graded questions per configuration** (`30` QA, `30` multi-hop RAG, `30` symbolic math) from `eval/test.jsonl` (SHA-256 locked in `eval/locks.json`). Brackets show **95% bootstrap CIs**; HTTP 429s count as **wrong** in primary accuracy.

<p align="center">
  <img src="docs/assets/pareto_cost_accuracy.png" alt="Cost vs Accuracy Pareto Frontier" width="49%" />
  <img src="docs/assets/execution_breakdown.png" alt="Execution Path Latency and Cost Breakdown" width="49%" />
</p>

| Configuration | Accuracy [95% CI] | Excl. 429s | Errors | P50 E2E | P95 E2E | Cost (90 q) | vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_large_baseline` | 61.1% [51.1–71.1] | 67.9% | 10 | 8.6 s | 46.3 s | $0.1256 | — |
| `always_large_with_tools` | 85.6% [77.8–92.2] | 87.5% | 2 | 2.3 s | 28.2 s | $0.0763 | −39.2% |
| `router_only` | 63.3% [53.3–73.3] | 63.3% | 0 | 2.3 s | 6.5 s | $0.0287 | −77.2% |
| `router_plus_tools` | **86.7% [78.9–93.3]** | 86.7% | **0** | 2.2 s | **5.0 s** | **$0.0349** | **−72.2%** |
| **`full_neuroroute`** | **84.4% [76.7–91.1]** | **86.4%** | 3 | **2.1 s** | 5.2 s | **$0.0364** | **−71.0%** |

| Execution Path (`full_neuroroute`, 150 req) | Share | Mean E2E Latency | Mean Tokens (In / Out) | Mean Cost / Req |
| :--- | :---: | :---: | :---: | :---: |
| **SymPy AST Offload (Local Sandbox)** | **18.4%** (`27 req`) | **21.5 ms** | `0 / 0` | **`$0.000000`** |
| **SQLite Semantic Cache Hit** | **19.7%** (`29 req`) | **28.6 ms** | `0` live hops | **`$0.000000`** |
| **Cold Miss (LLM / CRAG / Multimodal)** | **61.9%** (`91 req`) | **3,184.7 ms** | `441.2 / 279.1` | **`$0.000402`** |

---

## **Project Structure**

```text
neuroroute-snh26/
├── backend/
│   └── app/
│       ├── main.py                  # FastAPI + SSE streaming inference engine (/v1/infer, /v1/health, /v1/metrics)
│       ├── router/
│       │   └── pre_router.py        # 3-stage zero-LLM cascade (Regex/AST guards -> CPU ONNX -> bge-small + BM25)
│       ├── dag/
│       │   ├── executor.py          # Bounded DAG runner enforcing max_hops = 2 and provider failover
│       │   ├── math_tool.py         # Restricted AST + SymPy symbolic math evaluator ($0 token offload)
│       │   └── gate.py              # Multi-signal Confidence Gate (Pydantic schema, CRAG grade, router margin)
│       ├── rag/                     # Qdrant hybrid RRF retrieval (neuroroute_corpus) + Corrective RAG grader
│       └── bandit/
│           └── bandit.py            # Online LinUCB contextual bandit with Hop-1 credit assignment & SQLite cache
├── frontend/                        # Next.js + TypeScript live observability console (Console, Telemetry, Benchmark)
├── eval/
│   ├── run_benchmark.py             # 5-way held-out ablation runner with 95% bootstrap confidence intervals
│   ├── locks.json                   # SHA-256 cryptographic locks for held-out test splits
│   └── check_readme.py              # Automated CI verifier matching README claims to benchmark artifacts
├── deploy/
│   └── docker-compose.yml           # Production AWS EC2 stack (FastAPI container + Caddy 2 automatic TLS)
├── docs/
│   ├── Architecture.md              # End-to-end system design & routing invariants
│   ├── Benchmarks.md                # Full held-out ablation tables & execution breakdowns
│   ├── Security_and_Boundaries.md   # AST sandbox isolation & prompt-guard threat model
│   └── assets/                      # Live console screenshot & benchmark charts
├── examples/
│   └── demo_queries.py              # Zero-dependency CLI walkthrough against live EC2 endpoint
└── .github/workflows/               # Automated CI running pytest suite + README claim verification
```
---

## Verification & Quickstart

```powershell
.\.venv\Scripts\python.exe -m pytest -q                    # 121 passed
.\.venv\Scripts\python.exe -m eval.check_gold              # 160 rows audited vs 30 documents
.\.venv\Scripts\python.exe -m eval.check_readme            # Verifies README claims match artifacts
```

- **Backend:** `.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000`
- **Frontend:** `cd frontend && npm install && npm run dev`
- **EC2 Deploy:** `docker compose --env-file .env -f deploy/docker-compose.yml up -d --build`

---

## **License**

Built by **Kishan Singh** for **SNH'26** · Licensed under the [MIT License](LICENSE).
