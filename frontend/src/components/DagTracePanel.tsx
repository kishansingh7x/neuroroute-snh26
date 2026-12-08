"use client";

import { AnswerText } from "@/components/AnswerText";
import type {
  DagNodeRuntimeState,
  GateCheckEvent,
  InferResponse,
  RouteDecisionEvent,
  SseEventRecord,
} from "@/lib/types";

interface DagTracePanelProps {
  isStreaming: boolean;
  routeDecision: RouteDecisionEvent | null;
  nodeStates: DagNodeRuntimeState[];
  latestGate: GateCheckEvent | null;
  streamedAnswer: string;
  finalResult: InferResponse | null;
  events: SseEventRecord[];
  errorBanner: { code: string; message: string; failoverAttempted: boolean } | null;
}

const STATUS_STYLE: Record<DagNodeRuntimeState["status"], { border: string; badge: string; label: string }> = {
  idle: { border: "border-(--color-rule)", badge: "text-(--color-muted)", label: "" },
  running: { border: "border-(--color-accent)", badge: "text-(--color-accent)", label: "running" },
  ok: { border: "border-(--color-rule-2)", badge: "text-(--color-success)", label: "ok" },
  failed: { border: "border-(--color-error)", badge: "text-(--color-error)", label: "failed" },
  skipped: { border: "border-(--color-rule)", badge: "text-(--color-muted)", label: "skipped" },
};

function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return value.toFixed(digits);
}

export function DagTracePanel({
  isStreaming,
  routeDecision,
  nodeStates,
  latestGate,
  streamedAnswer,
  finalResult,
  events,
  errorBanner,
}: DagTracePanelProps) {
  const effectiveMargin = routeDecision?.margin ?? latestGate?.signals.margin ?? finalResult?.confidence_gate.router_margin;
  const effectivePreRouterMs = routeDecision?.pre_router_ms ?? finalResult?.telemetry.pre_router_ms;
  const cachedRouter = finalResult?.execution_path.find((s) => s.startsWith("router:"))?.replace("router:", "");
  const displayedAnswer = finalResult?.answer ?? streamedAnswer;

  return (
    <section
      aria-label="Execution DAG and live SSE trace"
      className="@container flex min-w-0 flex-col gap-3"
    >
      {/* Failover or Error Banner */}
      {finalResult?.provider_failover && (
        <div
          role="status"
          className="cut border border-(--color-accent) bg-(--color-paper-2) px-3 py-2 text-[12px] text-(--color-accent)"
        >
          <span className="font-medium">Failover:</span> cross-provider failover
          activated; served by{" "}
          <span className="font-mono-tabular text-(--color-ink)">
            {finalResult.telemetry.provider} ({finalResult.telemetry.gen_ai_request_model})
          </span>
          .
        </div>
      )}

      {errorBanner && (
        <div
          role="alert"
          className="border border-(--color-error) bg-(--color-paper-2) px-3 py-2 text-[12px] text-(--color-error)"
        >
          <div className="font-mono-tabular font-medium">
            Error {errorBanner.code}, failover attempted: {errorBanner.failoverAttempted ? "yes" : "no"}
          </div>
          <p className="mt-1 text-(--color-ink)">{errorBanner.message}</p>
        </div>
      )}

      {/* Live Streamed Output */}
      <div id="answer-panel" className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Answer
          </h2>
          <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">
            {finalResult
              ? `${finalResult.telemetry.output_tokens} out tokens`
              : isStreaming
                ? "replaying final answer (token_delta)"
                : "awaiting query"}
          </span>
        </div>

        <div className="mt-2 min-h-[112px] break-words bg-(--color-paper-2) p-3 text-[14px] leading-relaxed text-(--color-ink)">
          {displayedAnswer ? (
            <AnswerText text={displayedAnswer} />
          ) : (
            <span className="text-(--color-muted)">
              Run a query to see the route, each node and the answer here.
            </span>
          )}
        </div>
      </div>


      {/* 6-Component Execution DAG Nodes */}
      <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex items-center justify-between border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Execution graph
          </h2>
          <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">
            {finalResult
              ? `${finalResult.hops_used}/2 hops, ${finalResult.cache_hit ? "cache hit" : "live"}`
              : isStreaming
                ? "streaming SSE"
                : "ready"}
          </span>
        </div>

        <RouteStrip routeDecision={routeDecision} nodeStates={nodeStates} finalResult={finalResult} />

        <div className="mt-3 grid grid-cols-[repeat(auto-fill,minmax(min(100%,180px),1fr))] gap-2">
          {nodeStates.map((node) => {
            const st = STATUS_STYLE[node.status];
            return (
              <div
                key={node.id}
                className={`cut-s border ${st.border} bg-(--color-paper) p-2 transition-[border-color] duration-120`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium leading-tight text-(--color-ink)">
                    {node.label}
                  </span>
                  <span className={`font-mono-tabular inline-flex shrink-0 items-center text-[11px] ${st.badge}`}>
                                        {st.label}
                  </span>
                </div>
                <div className="font-mono-tabular mt-1 flex items-center justify-between text-[11px] text-(--color-ink-2)">
                  <span className="min-w-0 truncate">{node.id}</span>
                  <span className="shrink-0 pl-2">{node.latencyMs !== null ? `${node.latencyMs.toFixed(1)} ms` : "--"}</span>
                </div>
                <div className="font-mono-tabular mt-1 truncate text-[11px] text-(--color-muted)">
                  {node.model ? `${node.provider ?? "local"} / ${node.model}` : "—"}
                </div>
                {(node.cragGrade || node.toolExitCode !== null || node.hop !== null) && (
                  <div className="font-mono-tabular mt-1 flex flex-wrap gap-2 text-[11px] text-(--color-ink-2)">
                    {node.hop !== null && <span>hop {node.hop}/2</span>}
                    {node.cragGrade && (
                      <span
                        className={
                          node.cragGrade === "Correct"
                            ? "text-(--color-success)"
                            : node.cragGrade === "Ambiguous"
                              ? "text-(--color-accent)"
                              : "text-(--color-error)"
                        }
                      >
                        CRAG:{node.cragGrade}
                      </span>
                    )}
                    {node.toolExitCode !== null && <span>exit={node.toolExitCode}</span>}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Pre-Router Decision Telemetry Header */}
      <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Route decision
          </h2>
          <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">
            {routeDecision
              ? `trace ${routeDecision.trace_id.slice(0, 8)}`
              : finalResult
                ? `trace ${finalResult.trace_id.slice(0, 8)}${finalResult.cache_hit ? " \u00b7 cached" : ""}`
                : isStreaming
                  ? "awaiting route_decision"
                  : "idle"}
          </span>
        </div>

        <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-2 text-[12px] @md:grid-cols-3">
          <div>
            <dt className="text-(--color-ink-2)">Source</dt>
            <dd className="font-mono-tabular mt-0.5 text-(--color-ink)">
              {routeDecision
                ? routeDecision.router_source
                : finalResult?.cache_hit
                  ? cachedRouter
                    ? `cache (${cachedRouter})`
                    : "semantic_cache"
                  : "--"}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-ink-2)">Domain</dt>
            <dd className="font-mono-tabular mt-0.5 truncate text-(--color-ink)" title={routeDecision?.domain ?? undefined}>
              {routeDecision?.domain ?? (finalResult?.cache_hit ? "cached" : "--")}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-ink-2)">Complexity</dt>
            <dd className="font-mono-tabular mt-0.5 text-(--color-ink)">
              {formatNumber(routeDecision?.complexity_score, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-ink-2)">Confidence</dt>
            <dd className="font-mono-tabular mt-0.5 text-(--color-ink)">
              {formatNumber(routeDecision?.confidence, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-ink-2)">Margin</dt>
            <dd className="font-mono-tabular mt-0.5 text-(--color-ink)">
              {formatNumber(effectiveMargin, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-ink-2)">Pre-Router</dt>
            <dd className="font-mono-tabular mt-0.5 text-(--color-ink)">
              {effectivePreRouterMs !== undefined ? `${effectivePreRouterMs.toFixed(2)} ms` : "--"}
            </dd>
          </div>
        </dl>

        {(routeDecision || finalResult?.cache_hit) && (
          <div className="mt-2 flex flex-wrap items-center gap-3 border-t border-(--color-rule) pt-2 text-[12px] text-(--color-ink-2)">
            {routeDecision ? (
              <span>
                Bandit arm:{" "}
                <span className="font-mono-tabular text-(--color-ink)">{routeDecision.bandit_arm}</span>
              </span>
            ) : (
              <span>
                Cache:{" "}
                <span className="font-mono-tabular text-(--color-ink)">
                  semantic hit ({finalResult?.hops_used ?? 0} hops)
                </span>
              </span>
            )}
            <span>
              Preset:{" "}
              <span className="font-mono-tabular text-(--color-ink)">
                {(routeDecision ?? finalResult)?.preset}
              </span>
            </span>
          </div>
        )}
      </div>

      {/* Chronological SSE Event Log */}
      <div className="graphite cut overflow-hidden border border-(--color-graphite-2)">
        <div className="flex items-center justify-between bg-(--color-graphite-2) px-3 py-2">
          <h2 className="text-[14px] font-medium !text-(--color-graphite-ink)">Event log</h2>
          <span className="font-mono-tabular text-[12px] text-(--color-graphite-muted)">
            {events.length} events
          </span>
        </div>

        <div className="max-h-56 overflow-x-auto overflow-y-auto px-3 pb-2 instrument-scroll">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-(--color-graphite-2) text-(--color-graphite-muted)">
                <th className="py-2 pr-3 font-medium">t+ms</th>
                <th className="py-2 pr-3 font-medium">Event</th>
                <th className="py-2 font-medium">Detail</th>
              </tr>
            </thead>
            <tbody className="font-mono-tabular">
              {events.length === 0 ? (
                <tr>
                  <td colSpan={3} className="py-3 text-(--color-graphite-muted)">
                    No events yet. Run a query to stream them here.
                  </td>
                </tr>
              ) : (
                collapseDeltas(events).map(({ ev, count, chars }) => (
                  <tr key={ev.id} className="border-b border-(--color-graphite-2)">
                    <td className="py-1.5 pr-3 text-(--color-graphite-muted)">{ev.timestampMs.toFixed(1)}</td>
                    <td className="py-1.5 pr-3 text-(--color-accent-2)">{ev.type}</td>
                    <td className="py-1.5 text-(--color-graphite-ink)">{count > 1 ? `${count} chunks, ${chars} chars` : summarizeEvent(ev)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

function summarizeEvent(ev: SseEventRecord): string {
  switch (ev.type) {
    case "route_decision":
      return `src=${ev.data.router_source} domain=${ev.data.domain ?? "--"} arm=${ev.data.bandit_arm} pre=${ev.data.pre_router_ms.toFixed(2)}ms`;
    case "node_start":
      return `hop=${ev.data.hop} node=${ev.data.node_id} provider=${ev.data.provider} model=${ev.data.model}`;
    case "node_complete":
      return `hop=${ev.data.hop} node=${ev.data.node_id} status=${ev.data.status} latency=${ev.data.latency_ms.toFixed(1)}ms${ev.data.crag_grade ? ` crag=${ev.data.crag_grade}` : ""}${ev.data.tool_exit_code !== null && ev.data.tool_exit_code !== undefined ? ` exit=${ev.data.tool_exit_code}` : ""}`;
    case "gate_check":
      return `hop=${ev.data.hop} passed=${String(ev.data.passed)} margin=${ev.data.signals.margin.toFixed(3)}${ev.data.escalate_to ? ` escalate_to=${ev.data.escalate_to}` : ""}`;
    case "token_delta":
      return `${ev.data.delta.length} chars`;
    case "final_result":
      return `hops=${ev.data.hops_used} cache_hit=${String(ev.data.cache_hit)} cost=$${ev.data.telemetry.cost_usd.toFixed(6)} total=${ev.data.telemetry.total_latency_ms.toFixed(1)}ms`;
    case "error":
      return `${ev.data.code}: ${ev.data.message}`;
  }
}

function collapseDeltas(events: SseEventRecord[]): { ev: SseEventRecord; count: number; chars: number }[] {
  const rows: { ev: SseEventRecord; count: number; chars: number }[] = [];
  for (const ev of events) {
    const last = rows[rows.length - 1];
    if (ev.type === "token_delta" && last && last.ev.type === "token_delta") {
      last.count += 1;
      last.chars += ev.data.delta.length;
    } else {
      rows.push({ ev, count: 1, chars: ev.type === "token_delta" ? ev.data.delta.length : 0 });
    }
  }
  return rows;
}

function RouteStrip({
  routeDecision,
  nodeStates,
  finalResult,
}: {
  routeDecision: RouteDecisionEvent | null;
  nodeStates: DagNodeRuntimeState[];
  finalResult: InferResponse | null;
}) {
  const hops = nodeStates.filter((n) => n.status !== "idle" && n.status !== "skipped");
  const labelOf = (id: string) => nodeStates.find((n) => n.id === id)?.label ?? id;
  const cached = !routeDecision && hops.length === 0 && finalResult?.cache_hit;
  const stops = cached
    ? [
        {
          key: "cache",
          label: "Semantic cache",
          meta: `${finalResult.telemetry.total_latency_ms.toFixed(1)} ms`,
          active: true,
          running: false,
          failed: false,
        },
        ...finalResult.execution_path.map((id) => ({
          key: id,
          label: labelOf(id),
          meta: "cached",
          active: true,
          running: false,
          failed: false,
        })),
      ]
    : [
    {
      key: "router",
      label: "Router",
      meta: routeDecision ? `${routeDecision.pre_router_ms.toFixed(2)} ms` : "—",
      active: !!routeDecision,
      running: false,
      failed: false,
    },
    ...hops.map((n) => ({
      key: n.id,
      label: n.label,
      meta: n.latencyMs !== null ? `${n.latencyMs.toFixed(1)} ms` : "…",
      active: true,
      running: n.status === "running",
      failed: n.status === "failed",
    })),
  ];

  const lastActive = stops.length - 1;

  return (
    <div className="cut-s mt-3 border border-(--color-rule) bg-(--color-paper) px-4 pt-3 pb-4">
      <ol aria-label="Route taken" className="relative flex items-start overflow-x-auto pb-1 instrument-scroll">
        {stops.map((stop, i) => {
          const tone = stop.failed
            ? "text-(--color-error)"
            : stop.running || (stop.active && i === lastActive && stops.length > 1)
              ? "text-(--color-accent)"
              : stop.active
                ? "text-(--color-ink)"
                : "text-(--color-muted)";
          return (
            <li key={stop.key} className="relative flex min-w-[128px] shrink-0 flex-col pr-6">
              {/* the ruler: a hairline with a notched tick at each stop */}
              <span aria-hidden className="relative block h-4">
                <span
                  className={`absolute top-1/2 left-0 h-px ${i === lastActive ? "w-3" : "w-full"} ${
                    stop.active ? "bg-(--color-accent)" : "bg-(--color-rule-2)"
                  }`}
                />
                <span
                  className={`absolute top-0 left-0 h-4 w-[2px] ${
                    stop.failed ? "bg-(--color-error)" : stop.active ? "bg-(--color-accent)" : "bg-(--color-rule-2)"
                  }`}
                />
              </span>
              <span className={`mt-2 font-(family-name:--font-display) text-[22px] leading-none font-semibold tracking-[-0.02em] tabular-nums ${tone}`}>
                {stop.meta}
              </span>
              <span className="mt-1 text-[13px] text-(--color-ink-2)">{stop.label}</span>
            </li>
          );
        })}
        {stops.length === 1 && (
          <li className="self-end pb-0.5 text-[13px] text-(--color-muted)">Run a query to draw its route</li>
        )}
      </ol>
    </div>
  );
}
