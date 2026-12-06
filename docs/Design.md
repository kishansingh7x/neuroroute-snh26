---
title: UI & Observability Console Design Specification
aliases:
  - Design
  - UI Design
tags:
  - neuroroute
  - design
  - hallmark
phase: Phase 0
status: done
gate: Anti-slop UI tokens, layout, typography, and component density specified
updated: 2026-12-06
---

# NeuroRoute Console — UI Design Specification

> [!info] Design Mandate
> The console (`frontend/`, Next.js static export) uses the **Hallmark Cobalt** theme in app-screen scope: cool near-white paper ruled with hairlines, Familjen Grotesk heads over IBM Plex Sans, JetBrains Mono for machine values, keycap buttons, panels cut on two opposite corners, one graphite band and one electric cobalt signal. Tokens live in `frontend/src/app/tokens.css`; Floor rules in `base.css`; console rules in `globals.css`. Related: [[Architecture]], [[PRD]], [[Rules]].

## 1. Floor (non-negotiable)

- Every colour and font goes through a token (`var(--color-*)`, `var(--font-*)`); no hex literals in components. Tailwind classes use the `bg-(--color-paper)` form.
- No tracked-caps labels, no middle-dot meta strings, no decorative status dots, no emoji icons, no gradients, no `transition: all`.
- Native `<button>`s with all states (hover, active, focus-visible, disabled); `:focus-visible` is a 2px cobalt ring.
- No invented figures: every number is live backend telemetry or `eval/` results; empty values show `--`.
- `prefers-reduced-motion` honoured; motion is state only (120 ms key travel).
- Checked with `sloplint --scope app` (Hallmark): 0 FAIL, 0 REFLEX, 0 WARN on 2026-12-06.

## 1a. Page frame

- Sticky top bar (wordmark, live status, view tabs), then the **hero** (headline, one sentence, Run a query and See the benchmark keys, a working curl command, the benchmark line) over an animated ASCII field, then the active view, then the **footer** (wordmark, one sentence, links) over an animated ASCII "Neuro / Route" mast.
- Every button is a keycap; option groups are raised keys in a sunken tray with the chosen key pressed in. Selects are native `<select>` elements styled as keys.

## 1b. Responsive rules (no device breakpoints for spacing or type)

- **Fluid scale:** `--gutter: clamp(16px, 0.5rem + 4vw, 64px)`, `--gap-fluid`, `--pad-panel`, and every display size are `clamp()` values, so spacing and type move smoothly from a 320px phone to a 1440px container. `.shell` caps content at `--container` (1440px) and pads with `max(--gutter, env(safe-area-inset-*))`.
- **Container queries, not viewport queries:** each region reflows by the room it has. The header bar (`container: header`) moves its tabs to a full row of three equal keys under 43rem; the composer (`container: composer`) drops the Attach label to its icon under 26rem; the trace area adds the gate and backend column at `@4xl`; dashboards (`container: dash`) set tile and panel columns so rows are always full (eight tiles 1, 2 or 4 across; six tiles 1, 2 or 3; four panels 1, 2 or 4; three panels 1 or 3). Node cards use an intrinsic `repeat(auto-fill, minmax(min(100%, 180px), 1fr))` grid.
- **Measured header:** a ResizeObserver publishes the header's real height as `--header-h`; anchor scrolling (`scroll-padding-top`) and the dashboards' sticky filter bars use it, so nothing hides under the header when it wraps to two rows.
- **Input-aware:** `(pointer: coarse)` raises `--tap` to 44px for every key and tab; hover lifts apply only under `(hover: hover)`; the composer textarea is at least 16px so iOS never zooms; `viewport-fit=cover` with safe-area insets on header, gutters and footer.
- **Overflow:** `html, body { overflow-x: clip }`; wide tables scroll inside `.table-scroll` with the first column sticky. Verified 0px horizontal overflow at 320, 360, 375, 390, 414, 600, 768, 812 (landscape), 1024, 1280 and 1440.

## 2. Colour tokens (Cobalt, OKLCH)

| Token | Usage |
|---|---|
| `--color-paper-2` | Page background |
| `--color-paper` | Panels, header, query pane |
| `--color-paper-3` | Sunken trays (preset and view switchers) |
| `--color-rule` / `--color-rule-2` | 1px hairlines between rows and around panels / control borders |
| `--color-ink` / `--color-ink-2` / `--color-muted` | Primary text / secondary text and keys / meta and placeholders |
| `--color-accent` | The one cobalt signal: primary key (`Run query`), active route ruler, chart bar that matters, focus ring |
| `--color-accent-wash` | The `full_neuroroute` row in the benchmark table |
| `--color-graphite` family | The event log, the one dark band; event types in `--color-accent-2` |
| `--color-success` / `--color-error` | Pass/ok and fail/error text only |

Cobalt stays under about 5% of a screen. Charts are one grey series with cobalt on the bar that matters; no rainbow bars.

## 3. Type

- **Display (`--font-display`):** Familjen Grotesk 600 for panel titles, the wordmark, route-ruler figures and keys.
- **Body (`--font-body`):** IBM Plex Sans 400/500.
- **Machine values (`--font-outlier`, `.font-mono-tabular`):** JetBrains Mono with `tabular-nums` for trace ids, latencies, tokens, costs, margins, bandit scores and node ids. Never for labels.
- Sentence case everywhere (`Online`, `Pass`, `Cache hit`).

## 4. Layout Structure & Component Density

### Top bar
- Left: `NeuroRoute` wordmark (links to the top) and live status from `GET /v1/health` (`Connecting` / `Online, ONNX router, max N hops` / `Offline`). The API URL is not shown.
- Right: view tabs (`Console` | `Telemetry` | `Benchmark`) in a tray, persisted in `?view=` so Back works; a tab switches the view and scrolls to it.

### Console view
1. **Composer (centred, max 760px):** a title, one sentence, then a card holding an attachment chip tray (file name, size, remove), the auto-growing `<textarea>` (Enter runs, Shift+Enter adds a line, IME composition respected) and a toolbar: budget preset `<select>`, Attach (a key wrapping a visually hidden file input), and Run (cobalt key) / Stop / Retry. Example queries sit under it as small keys, one per route.
2. **Trace (paper band below):** the execution panel (route decision, route ruler, node grid, answer, graphite event log) with the confidence gate, cost ledger, bandit state and backend card beside it when the container is wide enough, under it otherwise.

### Benchmark view (comparison dashboard)
- Title and one line of run context; a sticky filter bar under the header with Configuration and Domain selects and Export CSV (the five rows for the chosen scope).
- **Key metrics:** eight tiles (accuracy, cost, p50 and p95 latency, router decision p50, escalation, provider errors, tokens). Each shows the selected configuration's figure with an arrow and delta against always-frontier (or against Full NeuroRoute when always-frontier is selected), a mini column chart of all five configurations with the selected one in cobalt, and a 2x2 grid of deltas against the other four. Green is better, red is worse, escalation is neutral; a configuration without a router reads "not measured", never 0 ms.
- **Breakdowns:** accuracy per graded domain and cost per configuration as bar lists; then the full table with the selected row washed; then provenance and the grader note.

### Telemetry view (comparison dashboard)
- Sticky filter bar: Provider select (filters the recent-span window), last sync time, Refresh, Export JSON.
- **Key metrics:** six tiles (requests, average latency, router decision, spend vs the frontier baseline, cache hit rate, tokens). Totals come from `/v1/metrics`; each tile's line and its 2x2 recent figures come from the recent span window, oldest left.
- **Breakdowns:** routes by domain, requests by provider, bandit pulls; then the bandit weights table and the recent spans table.

## 5. Interactive States & Edge Cases

- **Idle (Initial):** Shows ready DAG topology with `--` timings and empty trace instructions.
- **Streaming (SSE Open):** `Execute Trace` switches to `Cancel`; `node_start` updates node border and appends live timing row; `token_delta` streams without layout jump.
- **Provider Failover:** Displays explicit inline banner (`Failover: Groq -> Google AI Studio`) with exact reason from backend telemetry.
- **Error / Offline:** Displays exact HTTP/SSE status, endpoint URL (`NEXT_PUBLIC_API_URL`), and a `Retry` button—never empty-state masking.
