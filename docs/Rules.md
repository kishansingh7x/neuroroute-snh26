---
title: Engineering Rules & Governance
aliases:
  - Rules
  - Governance
tags:
  - neuroroute
  - rules
  - security
phase: Phase 0
status: done
gate: Zero-hardcoding, split isolation, skill matrix, and git rules locked
updated: 2026-12-03
---

# NeuroRoute Engineering Rules & Governance

> [!warning] Enforcement
> Every coding session must enforce these rules alongside `AGENTS.md`. Related: [[PRD]], [[Architecture]], [[Phases]], [[Design]].

## 1. Zero-Hardcoding Policy

- **Secrets:** All API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, deployment tokens) live strictly in `.env` (never committed). Commit `.env.example` with empty placeholder keys only.
- **Model & Routing Parameters:** All model IDs (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `whisper-large-v3-turbo`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`), per-1M-token pricing, provider timeouts, `max_hops = 2`, and preset budget lambdas ($\lambda$) must live in `backend/config.json`.
- **No Fabricated Outputs:** Never hardcode canned answers, synthetic telemetry numbers, or benchmark tables in source code or UI components.

## 2. Dataset & Evaluation Split Isolation (`40 / 120`)

> [!danger] Strict Leakage Boundary
> `eval/test.jsonl` (120 queries: 30/domain) must remain **untouched** until the final benchmark run.

- `eval/calibration.jsonl` (**40 queries: 10/domain**) is the ONLY dataset allowed for:
  - `semantic-router` `.fit()` calibration
  - DGX A100 ONNX classifier threshold calibration
  - Contextual bandit warm-start
- Never call `.fit()` on route utterances or on `eval/test.jsonl`.
- Deterministic split generation must use a fixed seed recorded in `backend/config.json` or the dataset generator header.

## 3. Library Whitelist & Blacklist

| Policy | Package / Pattern | Reason |
|---|---|---|
| **Blacklisted** | `litellm==1.82.8` | Security vulnerability **CVE-2026-42208** — never install |
| **Blacklisted** | Raw `eval()`, `exec()`, `pickle.loads()` on untrusted input | Arbitrary code execution; use `ast` + `sympy` sandbox for math |
| **Whitelisted** | `fastapi`, `uvicorn`, `pydantic>=2`, `onnxruntime`, `semantic-router[fastembed]`, `qdrant-client[fastembed]`, `sympy`, `opentelemetry-api`, `sqlite3`, `httpx` | Core backend runtime |
| **Whitelisted** | `next`, `react`, `typescript`, `tailwindcss`, `recharts` | Core static frontend (`output: 'export'`) |

## 4. Phase-by-Phase Skill Usage Matrix

| Skill | Phase 0 (Docs) | Phase 1 (Backend & Router) | Phase 2 (DAG & Tools) | Phase 3 (Frontend UI) | Phase 4 (Eval & A100 ONNX) | Phase 5 (EC2 + CF Deploy) |
|---|---|---|---|---|---|---|
| `gravitas` | Scoped planning & verification gates | Every multi-file edit & test run | Gate/tool integration & regression tests | Build/typecheck verification | Benchmark integrity & ablation checks | Live endpoint & SSE smoke verification |
| `ponytail` | Concise prose, zero bloat | Minimal single-purpose modules; root-cause fixes | Minimal DAG & sandboxed SymPy helpers | Zero speculative UI abstractions | Clean eval harness without wrappers | Minimal `Dockerfile` & `Caddyfile` |
| `code-review-and-quality` | — | Pre-merge check on gateway & router | Pre-merge check on SymPy sandbox & CRAG | Pre-merge check on SSE hook & state | Audit split isolation & token math | Audit `.env` handling & TLS headers |
| `unslop-anything` | Author [[Design]] | — | — | Enforce tokens, layout, zero AI slop on UI | — | Visual audit at 375/768/1280/1920 px |
| `obsidian-markdown` | Author `PRD`, `Architecture`, `Rules`, `Phases` | Create & update `docs/Memory.md` | Log DAG/CRAG updates in `docs/` | Log frontend endpoints in `docs/` | Record verified benchmark outputs | Record production URLs & ops notes |
| `obsidian-bases` | Author `Build-Tracker.base` | Update phase/status frontmatter | Update phase/status frontmatter | Update phase/status frontmatter | Update phase/status frontmatter | Mark all phases `done` |
| `json-canvas` | Author `System-DAG.canvas` | Sync node schema changes if any | Sync 6-component edge changes | — | — | Sync deployment nodes if needed |

## 5. Git Policy (Strict Manual-Only History)

- **NEVER** run `git commit`, `git push`, or `git tag`.
- **NEVER** add `Co-authored-by` trailers or automated attribution.
- Read-only checks (`git status --short`, `git diff`, `git log`) are permitted to verify workspace cleanliness.
