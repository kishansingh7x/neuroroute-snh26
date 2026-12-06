---
title: UI & Observability Console Design Specification
aliases:
  - Design
  - UI Design
tags:
  - neuroroute
  - design
  - unslop
phase: Phase 0
status: done
gate: Anti-slop UI tokens, layout, typography, and component density specified
updated: 2026-12-03
---

# NeuroRoute Console — UI Design Specification

> [!info] Design Mandate
> Built under `unslop-anything` rules. The Next.js frontend (`frontend/`, `output: 'export'`) must read like a **precision hardware/systems observability console** (logic analyzer + packet router debugger)—never a generic SaaS landing page or AI template. Related: [[Architecture]], [[PRD]], [[Rules]].

## 1. Anti-AI-Slop Floor (Non-Negotiable)

| Prohibited Pattern (`unslop-anything` ID) | Required Replacement |
|---|---|
| Marketing hero, "Welcome back!", or 3-card stat greeting | Open directly into the active inference workbench & DAG trace view |
| Purple/indigo gradients, glassmorphism, glow shadows (`slop-gradient`, `glow-shadow`, `glass-everywhere`) | Flat, opaque dark instrument surfaces with crisp `1px` structural hairline borders (`box-shadow: none`) |
| Sparkle icons, emoji icons, Lucide stock feature badges (`sparkle-icon`, `emoji-icon`, `icon-tile`) | Minimal geometric/monospace markers or plain text labels; no tinted icon squares |
| Decorative pulsing dots, `transition-all`, hover card scaling (`decorative-pulse`, `transition-all`, `hover-scale`) | Named property transitions (`border-color`, `opacity` 120ms); active SSE node indicated by solid border + explicit `[RUNNING]` text state; respect `prefers-reduced-motion: reduce` |
| Tracked-caps eyebrow labels & redundant subtitles (`tracked-caps-label`) | Direct panel titles with live numeric readouts (e.g., `Confidence Gate · Hop 1/2`) |
| `div` click handlers, missing focus rings (`clickable-div`, `focus-removed`) | Native `<button>`, `<a href>`, `<select>`, `<details>`; high-contrast `:focus-visible` ring (`2px solid #F59E0B`) |
| Invented stats, fake latency numbers, "Oops!" errors (`invented-stat`, `oops-error`) | Show real backend telemetry or explicit `--` / `Not run`; surface raw HTTP/SSE error code + retry control |

## 2. Color Palette & Surface Tokens

Dark-first instrument palette designed for `>= 4.5:1` body text contrast and `>= 3:1` UI boundary contrast:

| Token | Hex | Usage |
|---|---|---|
| `--bg-canvas` | `#0B0D10` | Root viewport background |
| `--bg-panel` | `#111419` | Primary workbench panes (input, DAG canvas, telemetry) |
| `--bg-recessed` | `#0D1014` | Log streams, JSON payloads, code/AST preview wells |
| `--bg-hover` | `#181D24` | Interactive row/button hover state |
| `--border-hairline` | `#232A34` | `1px solid` structural dividers between panes (zero soft shadows) |
| `--border-active` | `#3B4758` | Focused or selected node frame |
| `--text-primary` | `#E6EDF3` | Primary labels, answers, numeric readouts |
| `--text-secondary` | `#94A3B8` | Field keys, units, secondary metadata |
| `--text-muted` | `#64748B` | Axis ticks and inactive labels (never for body copy) |
| `--sig-pass` | `#10B981` | Pass/ok text only: gate `PASS`, CRAG `Correct`, node `ok` |
| `--sig-warn` | `#F59E0B` | The single accent ("lamp"): selected preset, online badge, running node, route strip, focus ring, CRAG `Ambiguous` |
| `--sig-escalate` | `#38BDF8` | Reserved; not used in the chrome |
| `--sig-fail` | `#EF4444` | Gate fail, CRAG `Incorrect`, sandbox rejection, provider error |

> [!warning] Semantic Discipline
> One accent (amber) marks the active or decisive item; everything else stays graphite. Green and red appear only as pass/fail text. Primary button is off-white (`#E6EDF3`) with dark text. Charts use one grey series with amber for the bar that matters—no rainbow bars.
> Color encodes **execution state only**—never decoration. Every colored status indicator must carry an explicit text label (`PASS`, `ESCALATE`, `FAIL`, `CACHE HIT`) so state remains unambiguous without color.

## 3. Typography & Numeric Discipline

- **UI Sans (`--font-sans`):** `IBM Plex Sans`, `system-ui`, `-apple-system`, sans-serif (avoid Inter-as-default template styling).
- **Tabular Monospace (`--font-mono`):** `JetBrains Mono`, `IBM Plex Mono`, `ui-monospace`, monospace with:
  ```css
  font-variant-numeric: tabular-nums;
  ```
- **Mandatory Monospace Scope:** All `trace_id`s, `pre_router_ms`, `latency_ms`, `input_tokens`, `output_tokens`, `cost_usd`, ONNX probability margins, bandit UCB scores, `hop` counters (`1/2`), and HTTP status codes.
- **Scale & Line Height:** Compact instrument hierarchy (`12px` metadata/table cells, `13px` controls, `14px` body/answers, `16px` section headers) with no oversized marketing display headings.

## 4. Layout Structure & Component Density

### Desktop Workbench (`>= 1280px`)
Three-column fixed-chrome split workbench (`100dvh`, internal pane scrolling, `1px` hairline grid, `4px`–`6px` border radius, spacing on a 4px grid):

1. **Top Command Bar (`48px` height):**
   - Left: `NeuroRoute // SNH-AI-02` identifier + live backend health badge (`GET /v1/health`: `connecting` / `online · onnx router · 2 hops max` / `offline`). The API URL is not shown.
   - Center: Budget Preset Segmented Control (`<button>` group with `aria-pressed`):
     - `Edge / Low-Latency` (latency-first profile · wearable clients)
     - `Balanced` (`~600 ms` · RAG + Mid)
     - `High-Assurance` (`~2.5 s` · Multi-Model + Verifier)
   - Right: View Switcher (`Console` | `Telemetry` | `Benchmark`) persisted in URL query/hash so browser Back works.

2. **Left Pane (`320px`–`360px`):** Query & Stimulus Input
   - Multiline `<textarea>` with `<label>` (never placeholder-as-label, `>=16px` input text on mobile to prevent zoom).
   - Optional Media Attachment control (`image/*`, `audio/*`) displaying detected MIME + byte size.
   - Quick Scenario Selector (loads real queries from the 3 SNH'26 demo categories without faking results).
   - Primary `<button>` (`Run query`) + `Stop` `<button>` during active SSE.

3. **Center Pane (`minmax(0, 1fr)`):** Live 6-Component Execution DAG & Response
   - **Route strip (the focal moment):** a horizontal line of stops (Router → each node that ran, or Semantic cache → cached path) with per-stop latency, lit amber as the trace streams.
   - **Node grid:** Interactive node graph showing the 6 components (`Cache/Guard` → `Pre-Router [ONNX|Semantic]` → `Branch [Qdrant+CRAG | SymPy | Vision/Audio]` → `Tiers 1/2/3` → `Confidence Gate` → `Verifier`). Idle nodes show no status label; running nodes show the amber lamp; finished nodes show `ok`/`failed` with latency.
   - **Hop Event Timeline:** Chronological tabular stream of SSE events (`route_decision`, `node_start`, `node_complete`, `gate_check`); consecutive `token_delta` rows collapse into one `N chunks · M chars` row.
   - **Verified Output Pane:** Streamed answer with exact citations (`corpus.jsonl` chunk IDs + CRAG grade) or SymPy canonical expression.

4. **Right Pane (`340px`–`380px`):** Confidence Gate & OTel Telemetry Inspector
   - **Multi-Signal Confidence Gate Matrix:** 4-row dense table (`Tool Exit`, `Pydantic Schema`, `CRAG Grade`, `Router Margin`) with raw values and boolean verdict.
   - **Exact Cost & Token Ledger:** `gen_ai.request.model`, `provider` (flagging failover if triggered), `pre_router_ms`, `total_latency_ms`, `input_tokens`, `output_tokens`, `cost_usd`, `cache_hit`.
   - **Online Bandit State:** Current arm weights (`LinUCB` / `Thompson`) and `Score = lambda * reward - cost`.

### Benchmark & Ablation View
- **Config Comparison Table:** the 5 published benchmark configs (`baseline`, `always_large_with_tools`, `router_only`, `router_plus_tools`, `full_neuroroute`) with accuracy, cost and latency from `eval/` results.
- **Recharts Pareto Plot:** Latency/Cost vs. Quality scatter/line chart using the strict semantic palette—no rainbow series, no glowing bars, crisp SVG gridlines (`#1E2530`).
- **Router Ablation Block:** Side-by-side `Semantic-Router` vs. `A100-ONNX-Router` latency and accuracy deltas.

### Mobile & Narrow Viewports (`375px` – `768px`)
- Collapses split columns into stacked single-column flow with sticky Preset + Execute bar and `0px` horizontal overflow.
- Verified at `375px`, `768px`, `1280px`, `1920px`, and `200%` browser zoom in Phase 3.

## 5. Interactive States & Edge Cases

- **Idle (Initial):** Shows ready DAG topology with `--` timings and empty trace instructions.
- **Streaming (SSE Open):** `Execute Trace` switches to `Cancel`; `node_start` updates node border and appends live timing row; `token_delta` streams without layout jump.
- **Provider Failover:** Displays explicit inline banner (`Failover: Groq -> Google AI Studio`) with exact reason from backend telemetry.
- **Error / Offline:** Displays exact HTTP/SSE status, endpoint URL (`NEXT_PUBLIC_API_URL`), and a `Retry` button—never empty-state masking.
