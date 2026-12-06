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
  idle: { border: "border-[#232A34]", badge: "text-[#64748B]", label: "" },
  running: { border: "border-[#F59E0B]", badge: "text-[#F59E0B]", label: "running" },
  ok: { border: "border-[#3B4758]", badge: "text-[#10B981]", label: "ok" },
  failed: { border: "border-[#EF4444]", badge: "text-[#EF4444]", label: "failed" },
  skipped: { border: "border-[#232A34]", badge: "text-[#64748B]", label: "skipped" },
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
  const displayedAnswer = finalResult?.answer ?? streamedAnswer;

  return (
    <section
      aria-label="Execution DAG and live SSE trace"
      className="flex min-w-0 flex-col gap-3 bg-[#111419] p-3 lg:overflow-y-auto instrument-scroll"
    >
      {/* Pre-Router Decision Telemetry Header */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Route decision
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {routeDecision ? `trace ${routeDecision.trace_id.slice(0, 8)}` : isStreaming ? "awaiting route_decision" : "idle"}
          </span>
        </div>

        <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-2 text-[12px] sm:grid-cols-3">
          <div>
            <dt className="text-[#94A3B8]">Source</dt>
            <dd className="font-mono-tabular mt-0.5 text-[#E6EDF3]">
              {routeDecision ? routeDecision.router_source.toUpperCase() : "--"}
            </dd>
          </div>
          <div>
            <dt className="text-[#94A3B8]">Domain</dt>
            <dd className="font-mono-tabular mt-0.5 truncate text-[#E6EDF3]" title={routeDecision?.domain ?? undefined}>
              {routeDecision?.domain ?? "--"}
            </dd>
          </div>
          <div>
            <dt className="text-[#94A3B8]">Complexity</dt>
            <dd className="font-mono-tabular mt-0.5 text-[#E6EDF3]">
              {formatNumber(routeDecision?.complexity_score, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-[#94A3B8]">Confidence</dt>
            <dd className="font-mono-tabular mt-0.5 text-[#E6EDF3]">
              {formatNumber(routeDecision?.confidence, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-[#94A3B8]">Margin</dt>
            <dd className="font-mono-tabular mt-0.5 text-[#E6EDF3]">
              {formatNumber(effectiveMargin, 3)}
            </dd>
          </div>
          <div>
            <dt className="text-[#94A3B8]">Pre-Router</dt>
            <dd className="font-mono-tabular mt-0.5 text-[#E6EDF3]">
              {routeDecision ? `${routeDecision.pre_router_ms.toFixed(2)} ms` : "--"}
            </dd>
          </div>
        </dl>

        {routeDecision && (
          <div className="mt-2 flex flex-wrap items-center gap-3 border-t border-[#232A34] pt-2 text-[12px] text-[#94A3B8]">
            <span>
              Bandit arm:{" "}
              <span className="font-mono-tabular text-[#E6EDF3]">{routeDecision.bandit_arm}</span>
            </span>
            <span>
              Preset: <span className="font-mono-tabular text-[#E6EDF3]">{routeDecision.preset}</span>
            </span>
          </div>
        )}
      </div>

      {/* Failover or Error Banner */}
      {finalResult?.provider_failover && (
        <div
          role="status"
          className="rounded-md border border-[#F59E0B] bg-[#0D1014] px-3 py-2 text-[12px] text-[#F59E0B]"
        >
          <span className="font-mono-tabular font-medium">[FAILOVER]</span> Cross-provider failover
          activated; served by{" "}
          <span className="font-mono-tabular text-[#E6EDF3]">
            {finalResult.telemetry.provider} ({finalResult.telemetry.gen_ai_request_model})
          </span>
          .
        </div>
      )}

      {errorBanner && (
        <div
          role="alert"
          className="border border-[#EF4444] bg-[#0D1014] px-3 py-2 text-[12px] text-[#EF4444]"
        >
          <div className="font-mono-tabular font-medium">
            [ERROR {errorBanner.code}] failover_attempted={String(errorBanner.failoverAttempted)}
          </div>
          <p className="mt-1 text-[#E6EDF3]">{errorBanner.message}</p>
        </div>
      )}

      {/* 6-Component Execution DAG Nodes */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Execution graph
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {finalResult
              ? `hops ${finalResult.hops_used}/2 · ${finalResult.cache_hit ? "CACHE HIT" : "LIVE"}`
              : isStreaming
                ? "streaming SSE"
                : "ready"}
          </span>
        </div>

        <RouteStrip routeDecision={routeDecision} nodeStates={nodeStates} finalResult={finalResult} />

        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {nodeStates.map((node) => {
            const st = STATUS_STYLE[node.status];
            return (
              <div
                key={node.id}
                className={`rounded border ${st.border} bg-[#111419] p-2 transition-[border-color] duration-120`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium leading-tight text-[#E6EDF3]">
                    {node.label}
                  </span>
                  <span className={`font-mono-tabular inline-flex shrink-0 items-center text-[11px] ${st.badge}`}>
                    {node.status === "running" && <span aria-hidden className="lamp mr-2" />}
                    {st.label}
                  </span>
                </div>
                <div className="font-mono-tabular mt-1 flex items-center justify-between text-[11px] text-[#94A3B8]">
                  <span>{node.id}</span>
                  <span>{node.latencyMs !== null ? `${node.latencyMs.toFixed(1)} ms` : "--"}</span>
                </div>
                <div className="font-mono-tabular mt-1 truncate text-[11px] text-[#64748B]">
                  {node.model ? `${node.provider ?? "local"} · ${node.model}` : "—"}
                </div>
                {(node.cragGrade || node.toolExitCode !== null || node.hop !== null) && (
                  <div className="font-mono-tabular mt-1 flex flex-wrap gap-2 text-[11px] text-[#94A3B8]">
                    {node.hop !== null && <span>hop {node.hop}/2</span>}
                    {node.cragGrade && (
                      <span
                        className={
                          node.cragGrade === "Correct"
                            ? "text-[#10B981]"
                            : node.cragGrade === "Ambiguous"
                              ? "text-[#F59E0B]"
                              : "text-[#EF4444]"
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

      {/* Live Streamed Output */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Answer
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {finalResult
              ? `${finalResult.telemetry.output_tokens} out tokens`
              : isStreaming
                ? "replaying final answer (token_delta)"
                : "awaiting query"}
          </span>
        </div>

        <div className="mt-2 min-h-[112px] break-words bg-[#0B0D10] p-3 text-[14px] leading-relaxed text-[#E6EDF3]">
          {displayedAnswer ? (
            <AnswerText text={displayedAnswer} />
          ) : (
            <span className="text-[#64748B]">
              Run a query to see the route, each node and the answer here.
            </span>
          )}
        </div>
      </div>

      {/* Chronological SSE Event Log */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Event log
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {events.length} events
          </span>
        </div>

        <div className="mt-2 max-h-56 overflow-x-auto overflow-y-auto instrument-scroll">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[#232A34] text-[#94A3B8]">
                <th className="py-1.5 pr-3 font-medium">t+ms</th>
                <th className="py-1.5 pr-3 font-medium">Event</th>
                <th className="py-1.5 font-medium">Detail</th>
              </tr>
            </thead>
            <tbody className="font-mono-tabular">
              {events.length === 0 ? (
                <tr>
                  <td colSpan={3} className="py-3 text-[#64748B]">
                    No events yet.
                  </td>
                </tr>
              ) : (
                collapseDeltas(events).map(({ ev, count, chars }) => (
                  <tr key={ev.id} className="border-b border-[#181D24]">
                    <td className="py-1.5 pr-3 text-[#94A3B8]">{ev.timestampMs.toFixed(1)}</td>
                    <td className="py-1.5 pr-3 text-[#94A3B8]">{ev.type}</td>
                    <td className="py-1.5 text-[#E6EDF3]">{count > 1 ? `${count} chunks · ${chars} chars` : summarizeEvent(ev)}</td>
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

  return (
    <ol
      aria-label="Route taken"
      className="mt-3 flex items-start overflow-x-auto rounded border border-[#232A34] bg-[#0B0D10] px-4 py-3 instrument-scroll"
    >
      {stops.map((stop, i) => (
        <li key={stop.key} className="flex shrink-0 items-start">
          {i > 0 && <span aria-hidden className="mx-2 mt-[5px] h-px w-8 bg-[#F59E0B]/60 sm:w-12" />}
          <div className="flex flex-col items-start gap-1">
            <span className="flex items-center gap-2 text-[12px] text-[#E6EDF3]">
              <span
                aria-hidden
                className={`h-[10px] w-[10px] rounded-full border ${
                  stop.failed
                    ? "border-[#EF4444] bg-[#EF4444]"
                    : stop.running || (stop.active && i === stops.length - 1)
                      ? "border-[#F59E0B] bg-[#F59E0B]"
                      : stop.active
                        ? "border-[#F59E0B] bg-transparent"
                        : "border-[#3B4758] bg-transparent"
                }`}
              />
              {stop.label}
            </span>
            <span className="font-mono-tabular pl-[18px] text-[11px] text-[#94A3B8]">{stop.meta}</span>
          </div>
        </li>
      ))}
      {stops.length === 1 && (
        <li className="ml-4 self-center text-[12px] text-[#64748B]">Run a query to draw its route</li>
      )}
    </ol>
  );
}
