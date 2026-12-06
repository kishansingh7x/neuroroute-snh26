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

  const gateVerdict = gate ? (gate.passed ? "Pass" : "Fail") : "--";
  const gateColor = gate
    ? gate.passed
      ? "text-(--color-success)"
      : "text-(--color-error)"
    : "text-(--color-muted)";

  const cacheRate =
    metrics && metrics.total_requests > 0
      ? `${((metrics.cache_hits / metrics.total_requests) * 100).toFixed(1)}%`
      : "--";

  return (
    <aside
      aria-label="Confidence gate and OTel telemetry inspector"
      className="flex min-w-0 flex-col gap-3"
    >
      {/* Multi-Signal Confidence Gate */}
      <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex items-center justify-between border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Confidence gate{" "}
            <span className="font-mono-tabular text-[12px] font-normal tracking-normal text-(--color-muted)">
              hop {finalResult?.hops_used ?? latestGate?.hop ?? 0}/{health?.max_hops ?? 2}
            </span>
          </h2>
          <span className={`font-mono-tabular text-[12px] font-medium ${gateColor}`}>
            {gateVerdict}
          </span>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <tbody className="font-mono-tabular">
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Tool Exit</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {gate?.tool_exit_code !== null && gate?.tool_exit_code !== undefined
                  ? String(gate.tool_exit_code)
                  : latestGate
                    ? latestGate.signals.tool_ok
                      ? "OK (n/a)"
                      : "Error"
                    : "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Pydantic Schema</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {gate ? (gate.schema_valid ? "Valid" : "Invalid") : "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">CRAG Grade</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {gate?.crag_grade ?? "--"}
              </td>
            </tr>
            <tr>
              <td className="py-1.5 text-(--color-ink-2)">Router Margin</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {gate ? gate.router_margin.toFixed(4) : "--"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Exact Trace Cost & Token Ledger */}
      <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex items-center justify-between border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Cost &amp; latency
          </h2>
          <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">
            {finalResult ? (finalResult.cache_hit ? "Cache hit" : "Executed") : "--"}
          </span>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <tbody className="font-mono-tabular">
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Model</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult?.telemetry.gen_ai_request_model ?? "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Provider</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult
                  ? `${finalResult.telemetry.provider}${finalResult.provider_failover ? " (failover)" : ""}`
                  : "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Pre-Router</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult ? `${finalResult.telemetry.pre_router_ms.toFixed(2)} ms` : "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Total Latency</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult ? `${finalResult.telemetry.total_latency_ms.toFixed(1)} ms` : "--"}
              </td>
            </tr>
            <tr className="border-b border-(--color-rule)">
              <td className="py-1.5 text-(--color-ink-2)">Tokens (in / out)</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult
                  ? `${finalResult.telemetry.input_tokens} / ${finalResult.telemetry.output_tokens}`
                  : "--"}
              </td>
            </tr>
            <tr>
              <td className="py-1.5 text-(--color-ink-2)">Cost (USD)</td>
              <td className="py-1.5 text-right text-(--color-ink)">
                {finalResult ? `$${finalResult.telemetry.cost_usd.toFixed(6)}` : "--"}
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Live System & LinUCB Bandit Summary */}
      <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3">
        <div className="flex items-center justify-between border-b border-(--color-rule) pb-2">
          <h2 className="text-[14px] font-medium text-(--color-ink)">
            Bandit &amp; cache
          </h2>
          <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">
            hit {cacheRate}
          </span>
        </div>

        <div className="font-mono-tabular mt-2 grid grid-cols-2 gap-2 border-b border-(--color-rule) pb-2 text-[12px]">
          <div>
            <span className="text-(--color-ink-2)">Requests: </span>
            <span className="text-(--color-ink)">{metrics ? metrics.total_requests : "--"}</span>
          </div>
          <div className="text-right">
            <span className="text-(--color-ink-2)">Savings: </span>
            <span className="text-(--color-success)">
              {metrics?.cost_savings_pct !== undefined ? `${metrics.cost_savings_pct.toFixed(1)}%` : "--"}
            </span>
          </div>
        </div>

        <table className="mt-2 w-full border-collapse text-[12px]">
          <thead>
            <tr className="border-b border-(--color-rule) text-(--color-ink-2)">
              <th className="py-1 text-left font-medium">Arm</th>
              <th className="py-1 text-right font-medium">Pulls</th>
              <th className="py-1 text-right font-medium">Avg Score</th>
            </tr>
          </thead>
          <tbody className="font-mono-tabular">
            {metrics?.bandit_arms?.length ? (
              metrics.bandit_arms.map((arm) => (
                <tr key={arm.arm} className="border-b border-(--color-rule)">
                  <td className="py-1.5 text-(--color-ink)">{arm.arm}</td>
                  <td className="py-1.5 text-right text-(--color-ink-2)">{arm.pulls}</td>
                  <td className="py-1.5 text-right text-(--color-ink)">{arm.avg_score.toFixed(3)}</td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan={3} className="py-2 text-(--color-muted)">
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
