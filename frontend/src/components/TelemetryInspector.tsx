"use client";

import type {
  GateCheckEvent,
  HealthResponse,
  InferResponse,
  MetricsResponse,
} from "@/lib/types";

interface TelemetryInspectorProps {
  latestGate: GateCheckEvent | null;
  finalResult: InferResponse | null;
  health: HealthResponse | null;
  metrics: MetricsResponse | null;
}

export function TelemetryInspector({
  latestGate,
  finalResult,
  health,
  metrics,
}: TelemetryInspectorProps) {
  const gate = finalResult?.confidence_gate ?? (latestGate
    ? {
        passed: latestGate.passed,
        tool_exit_code: null,
        schema_valid: latestGate.signals.schema_valid,
        crag_grade: latestGate.signals.crag_grade,
        router_margin: latestGate.signals.margin,
      }
    : null);

  const gateVerdict = gate ? (gate.passed ? "PASS" : "FAIL") : "--";
  const gateColor = gate
    ? gate.passed
      ? "text-[#10B981]"
      : "text-[#EF4444]"
    : "text-[#64748B]";

  const cacheRate =
    metrics && metrics.total_requests > 0
      ? `${((metrics.cache_hits / metrics.total_requests) * 100).toFixed(1)}%`
      : "--";

  return (
    <aside
      aria-label="Confidence gate and OTel telemetry inspector"
      className="flex min-w-0 flex-col gap-3 border-t border-[#232A34] bg-[#111419] p-3 lg:border-t-0 lg:border-l lg:overflow-y-auto instrument-scroll"
    >
      {/* Multi-Signal Confidence Gate */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Confidence Gate · Hop {finalResult?.hops_used ?? latestGate?.hop ?? 0}/{health?.max_hops ?? 2}
          </h2>
          <span className={`font-mono-tabular text-[12px] font-medium ${gateColor}`}>
            {gateVerdict}
          </span>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <tbody className="font-mono-tabular">
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Tool Exit</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {gate?.tool_exit_code !== null && gate?.tool_exit_code !== undefined
                  ? String(gate.tool_exit_code)
                  : latestGate
                    ? latestGate.signals.tool_ok
                      ? "OK (n/a)"
                      : "ERR"
                    : "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Pydantic Schema</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {gate ? (gate.schema_valid ? "VALID" : "INVALID") : "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">CRAG Grade</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {gate?.crag_grade ?? "--"}
              </td>
            </tr>
            <tr>
              <td className="py-1.5 text-[#94A3B8]">Router Margin</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {gate ? gate.router_margin.toFixed(4) : "--"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Exact Trace Cost & Token Ledger */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Cost &amp; latency
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {finalResult ? (finalResult.cache_hit ? "CACHE HIT" : "EXECUTION") : "--"}
          </span>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <tbody className="font-mono-tabular">
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Model</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult?.telemetry.gen_ai_request_model ?? "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Provider</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult
                  ? `${finalResult.telemetry.provider}${finalResult.provider_failover ? " (failover)" : ""}`
                  : "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Pre-Router</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult ? `${finalResult.telemetry.pre_router_ms.toFixed(2)} ms` : "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Total Latency</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult ? `${finalResult.telemetry.total_latency_ms.toFixed(1)} ms` : "--"}
              </td>
            </tr>
            <tr className="border-b border-[#181D24]">
              <td className="py-1.5 text-[#94A3B8]">Tokens (in / out)</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult
                  ? `${finalResult.telemetry.input_tokens} / ${finalResult.telemetry.output_tokens}`
                  : "--"}
              </td>
            </tr>
            <tr>
              <td className="py-1.5 text-[#94A3B8]">Cost (USD)</td>
              <td className="py-1.5 text-right text-[#E6EDF3]">
                {finalResult ? `$${finalResult.telemetry.cost_usd.toFixed(6)}` : "--"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Live System & LinUCB Bandit Summary */}
      <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">
            Bandit &amp; cache
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            hit {cacheRate}
          </span>
        </div>

        <div className="font-mono-tabular mt-2 grid grid-cols-2 gap-2 border-b border-[#232A34] pb-2 text-[12px]">
          <div>
            <span className="text-[#94A3B8]">Requests: </span>
            <span className="text-[#E6EDF3]">{metrics ? metrics.total_requests : "--"}</span>
          </div>
          <div className="text-right">
            <span className="text-[#94A3B8]">Savings: </span>
            <span className="text-[#10B981]">
              {metrics?.cost_savings_pct !== undefined ? `${metrics.cost_savings_pct.toFixed(1)}%` : "--"}
            </span>
          </div>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <thead>
            <tr className="border-b border-[#232A34] text-[#94A3B8]">
              <th className="py-1 text-left font-medium">Arm</th>
              <th className="py-1 text-right font-medium">Pulls</th>
              <th className="py-1 text-right font-medium">Avg Score</th>
            </tr>
          </thead>
          <tbody className="font-mono-tabular">
            {metrics?.bandit_arms?.length ? (
              metrics.bandit_arms.map((arm) => (
                <tr key={arm.arm} className="border-b border-[#181D24]">
                  <td className="py-1.5 text-[#E6EDF3]">{arm.arm}</td>
                  <td className="py-1.5 text-right text-[#94A3B8]">{arm.pulls}</td>
                  <td className="py-1.5 text-right text-[#E6EDF3]">{arm.avg_score.toFixed(3)}</td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={3} className="py-2 text-[#64748B]">
                  No bandit telemetry loaded.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </aside>
  );
}
