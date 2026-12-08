# NeuroRoute — Self-Optimizing AI Inference Engine

**SNH'26 · AI Track · Problem statement SNH-AI-02 (Self-Optimizing AI Inference Architecture)**

NeuroRoute decides, per query, *how much model* a question needs. A zero-LLM pre-router sends math to a
sandboxed SymPy solver, private-document questions to retrieval (CRAG), and everything else to the cheapest
model tier that can answer. A confidence gate checks every answer and escalates at most one hop when it fails.
A contextual bandit learns which tier to pick from verified outcomes.

- **Live console:** https://neuroroute.pages.dev
- **API:** `https://16-178-140-247.sslip.io` (`GET /v1/health`, `GET /v1/metrics`, `POST /v1/infer`)
- **Benchmark report:** [docs/Benchmarks.md](docs/Benchmarks.md) · per-query rows in [eval/results/live/](eval/results/live/)

---

## Results (live run, held-out test split)

90 graded questions per configuration (30 factual, 30 multi-hop RAG, 30 symbolic math) from
`eval/test.jsonl`, which was never used for calibration. Brackets are 95% bootstrap confidence intervals.
Provider errors (Groq HTTP 429) count as **wrong** in the main column.

| Configuration | Accuracy [95% CI] | Excl. provider errors | Errors | P50 latency | Cost (90 q) | Cost vs baseline |
|---|---:|---:|---:|---:|---:|---:|
| Always frontier model (baseline) | 61.1% [51.1–71.1] | 67.9% | 10 | 8.6 s | $0.1256 | — |
| Frontier + tools, no router | 85.6% [77.8–92.2] | 87.5% | 2 | 2.3 s | $0.0763 | −39% |
| Router only | 63.3% [53.3–73.3] | 63.3% | 0 | 2.3 s | $0.0287 | −77% |
| Router + tools | 86.7% [78.9–93.3] | 86.7% | 0 | 2.2 s | $0.0349 | −72% |
| **Full NeuroRoute** | **84.4% [76.7–91.1]** | **86.4%** | 3 | **2.1 s** | **$0.0364** | **−71%** |

What the numbers say (and what they don't):

- **Accuracy comes from the tools; savings come from routing.** CRAG and the SymPy sandbox take RAG from
  0% to ~75% and math to 100%. Routing then delivers the same accuracy for **71% less cost** and **~4× lower
  median latency** than always calling the frontier model.
- **The baseline wins general-knowledge questions** (90% vs 80%). RAG questions are about a private corpus,
  so no model can answer them without retrieval.
- Multimodal rows use synthetic fixtures without an objective answer and are reported as **not graded**,
  never as passed.
- The pre-router's `<15 ms` design target is **not met** on the test laptop (p50 18.8 ms).
- The report header shows `git d7eff38 (dirty)`: the run was made on the Phase 4 working tree before it was
  committed (as `55cb8ef`). Pass/fail was then recomputed offline from the saved answers with the final
  graders (`--rescore`, no new API calls). Grader changes after the run only accepted notation variants
  (LaTeX, Unicode, `**bold**`); each has a must-fail test, and the change is logged in
  [docs/Memory.md](docs/Memory.md).

---

## How it works

```mermaid
flowchart LR
    Q[Query + optional image/audio] --> C{Cache<br/>exact + semantic}
    C -- hit --> R[Answer]
    C -- miss --> G[Deterministic guards<br/>regex / AST / MIME]
    G -- math --> M[SymPy AST sandbox]
    G -- media --> MM[Vision / audio model]
    G -- other --> S[Semantic router<br/>bge-small + BM25]
    S --> B[LinUCB bandit<br/>picks tier]
    S -- private-doc question --> RAG[Qdrant hybrid retrieval<br/>+ CRAG grader]
    RAG --> T
    B --> T[Tier 1 / 2 / 3 model]
    M --> V{Confidence gate}
    MM --> V
    T --> V
    V -- pass --> R
    V -- fail, hops < 2 --> T
```

| Component | What it does |
|---|---|
| **Pre-router** (`backend/app/router/`) | Guards catch math expressions, media and unsafe code without any LLM; `semantic-router` with `BAAI/bge-small-en-v1.5` + BM25, fitted only on `eval/calibration.jsonl`, scores the domain and complexity. An ONNX classifier is optional and **experimental** (not evaluated). |
| **Math tool** (`backend/app/dag/math_tool.py`) | Whitelisted Python-AST evaluator over SymPy. No `eval`/`exec`; exponent and length bounds. |
| **CRAG** (`backend/app/dag/crag.py`) | Embedded Qdrant, dense + sparse retrieval fused with RRF; chunks graded Correct / Ambiguous / Incorrect. *Incorrect* refuses to guess instead of escalating. |
| **Confidence gate** (`backend/app/dag/gate.py`) | Checks schema, truncation, tool exit code, CRAG grade, and whether the numbers in the answer are grounded in the retrieved context. Failure escalates once (`max_hops = 2`). |
| **Bandit** (`backend/app/router/bandit.py`) | LinUCB over the three tiers; rewarded only for the tier that actually produced the hop-1 answer, with its real cost. |
| **Gateway** (`backend/app/gateway/`) | Groq, Google AI Studio and NVIDIA NIM; per-model token/request limiters; failover only on transient errors; SQLite exact + semantic cache with an entity guard. |
| **Telemetry** (`backend/app/telemetry/`) | OpenTelemetry spans per DAG node stored in SQLite; `/v1/metrics` aggregates latency, cost and savings. |
| **Console** (`frontend/`) | Next.js static export: live SSE trace of each DAG node, telemetry and bandit state, and the benchmark report. |

Three presets trade latency against assurance: **Edge / Low-Latency**, **Balanced** and **High-Assurance**.

---

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q backend/tests      # 120 passed
.\.venv\Scripts\python.exe -m eval.check_gold              # checked 160 rows, 0 problem(s)
```

- **120 backend tests** cover the gateway, failover rules, guards, the math sandbox, CRAG, the gate, the
  cache, the bandit credit rule, the SSE executor and the graders. The grader tests include must-fail cases
  for every accepted answer shape.
- **`eval/check_gold.py`** recomputes every math gold answer with SymPy, checks that every RAG gold figure
  appears in (or is derived from) its supporting documents, and verifies the SHA-256 locks of the dataset
  in `eval/locks.json`.
- **Graders** (`eval/graders.py`) compare math by value through the same sandbox, require whole-word,
  non-negated facts, and require *every* fact of a RAG answer.

---

## Run it

### Local (Windows PowerShell; Python 3.13, Node 22+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.lock
Copy-Item .env.example .env        # then add GROQ_API_KEY, GEMINI_API_KEY, NVIDIA_API_KEY
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000
```

```powershell
cd frontend
Copy-Item .env.example .env.local  # NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
npm install
npm run dev                        # http://localhost:3000
```

### Docker (how the live API is deployed)

```bash
cp .env.example .env               # API keys, NEUROROUTE_DOMAIN, CORS_ALLOW_ORIGINS
docker compose --env-file .env -f deploy/docker-compose.yml up -d --build
curl https://$NEUROROUTE_DOMAIN/v1/health
```

Caddy obtains the HTTPS certificate automatically. Cache, bandit state, traces and the Qdrant index live
on a named volume and survive rebuilds. The UI is deployed separately on Cloudflare Pages
(root `frontend`, build `npm run build`, output `out`).

### Re-run the benchmark

```powershell
.\.venv\Scripts\python.exe -m eval.run_benchmark --mode live --no-failover
.\.venv\Scripts\python.exe -m eval.run_benchmark --rescore eval/results/live   # re-grade saved answers, no API calls
```

### Example request

```bash
curl -X POST https://16-178-140-247.sslip.io/v1/infer \
  -H "Content-Type: application/json" \
  -d '{"query": "Solve 2**x = 128 for real x", "preset": "balanced", "stream": false}'
```

---

## Repository layout

```
backend/
  app/            FastAPI app: router/, dag/, gateway/, telemetry/, config.py, schemas.py
  config.json     every model ID, price, limit, threshold and preset (nothing hard-coded in code)
  data/           RAG corpus (fictional devices and services)
  models/         optional ONNX classifier + tokenizer
  tests/          111 pytest tests
eval/             dataset generator, calibration (40) / test (120) split, graders, gold audit, benchmark harness
eval/results/live per-query outcomes and the report of the live run
deploy/           Dockerfile, docker-compose.yml, Caddyfile, entrypoint
frontend/         Next.js observability console
docs/             PRD, architecture, phases, design, benchmark report, verification log
```

---

## Limitations and future work

- The test split was available while the system was being built; a fresh, locked `test_v2` with
  unanswerable questions and hard negatives would be a stronger measure.
- The math tool is template-based (fast and exact on known phrasings); paraphrases fall back to an LLM.
  LLM-emitted tool calls into the same sandbox are the next step.
- Multimodal paths are exercised with synthetic fixtures and are not graded.
- The ONNX classifier's training script and data are not in the repository, so it is labelled
  experimental; the semantic router is the evaluated path.
- 15 benchmark rows failed with Groq rate limits on the preview frontier model. A per-model circuit
  breaker now skips a model that keeps failing; a model availability canary is not implemented yet.

---

## Stack

| Layer | Used for |
|---|---|
| **API** | FastAPI + Uvicorn serving `/v1/infer` as Server-Sent Events; Pydantic v2 request/response contracts; one shared `httpx` client for all provider calls |
| **Routing** | `semantic-router` with FastEmbed (`BAAI/bge-small-en-v1.5`) + BM25; optional ONNX Runtime classifier |
| **Retrieval** | Qdrant in embedded mode (no separate server), hybrid dense + sparse search |
| **Math** | SymPy behind a whitelisted AST evaluator |
| **State and telemetry** | SQLite for cache, bandit state and OpenTelemetry spans |
| **Models** | Groq, Google AI Studio and NVIDIA NIM; every model ID, price and limit lives in `backend/config.json` |
| **Console** | Next.js (static export), React, TypeScript, Tailwind CSS, Recharts |
| **Deployment** | Docker Compose + Caddy (automatic HTTPS) on AWS EC2; console on Cloudflare Pages |

Built by **Kishan Singh** for SNH'26.
