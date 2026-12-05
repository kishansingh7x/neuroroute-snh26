"use client";

import { useSyncExternalStore } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { BANDIT_FEATURE_LABELS } from "@/lib/config";
import type { HealthResponse, MetricsResponse } from "@/lib/types";

interface SystemDashboardProps {
  health: HealthResponse | null;
  metrics: MetricsResponse | null;
  healthError: string | null;
  lastUpdatedAt: string | null;
  onRefresh: () => void;
}

const DOMAIN_BAR_COLORS: Record<string, string> = {
  factual_qa: "#10B981",
  rag_multihop: "#38BDF8",
  math_symbolic: "#F59E0B",
  multimodal_high_risk: "#94A3B8",
};

const emptySubscribe = () => () => {};

export function SystemDashboard({
  health,
  metrics,
  healthError,
  lastUpdatedAt,
  onRefresh,
}: SystemDashboardProps) {
  const mounted = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false,
  );

  const cacheHitRatePct =
    metrics && metrics.total_requests > 0
      ? ((metrics.cache_hits / metrics.total_requests) * 100).toFixed(1)
      : "--";

  const activeProviders = health?.providers ?? metrics?.providers ?? [];

  const domainEntries = Object.entries(metrics?.domain_distribution ?? {}).map(
    ([domain, count]) => ({
      domain,
      count,
      fill: DOMAIN_BAR_COLORS[domain] ?? "#64748B",
    }),
  );

  const latencyChartData = metrics
    ? [
        {
          stage: "Pre-Router",
          ms: Number((metrics.avg_pre_router_ms ?? 0).toFixed(2)),
          fill: "#10B981",
        },
        {
          stage: "Total Inference",
          ms: Number(metrics.avg_latency_ms.toFixed(2)),
          fill: "#38BDF8",
        },
      ]
    : [];

  return (
    <div className="flex flex-1 flex-col gap-3 overflow-y-auto bg-[#0B0D10] p-3 instrument-scroll">
      {/* Header & Refresh Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border border-[#232A34] bg-[#111419] px-3 py-2">
        <div>
          <h1 className="text-[16px] font-semibold text-[#E6EDF3]">
            System Telemetry &amp; LinUCB Bandit Dashboard
          </h1>
          <p className="font-mono-tabular text-[12px] text-[#94A3B8]">
            Polling GET /v1/health &amp; GET /v1/metrics · last sync {lastUpdatedAt ?? "--"}
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="border border-[#3B4758] bg-[#0D1014] px-3 py-1.5 text-[13px] font-medium text-[#E6EDF3] transition-colors duration-120 hover:bg-[#181D24]"
        >
          Refresh Telemetry
        </button>
      </div>

      {healthError && (
        <div
          role="alert"
          className="border border-[#EF4444] bg-[#111419] px-3 py-2 text-[13px] text-[#EF4444]"
        >
          <span className="font-mono-tabular font-semibold">[BACKEND ERROR] </span>
          <span className="text-[#E6EDF3]">{healthError}</span>
        </div>
      )}

      {/* KPI Strip: Providers, Cache Hit Rate, Latency Breakdown, Cost Savings */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
        {/* Active Providers */}
        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-1.5">
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">Active Providers</h2>
            <span
              className={`font-mono-tabular text-[12px] font-semibold ${
                health?.status === "ok" ? "text-[#10B981]" : "text-[#EF4444]"
              }`}
            >
              {health?.status === "ok" ? "ONLINE" : "OFFLINE"}
            </span>
          </div>
          <ul className="font-mono-tabular mt-2 flex flex-col gap-1 text-[12px]">
            {activeProviders.length > 0 ? (
              activeProviders.map((prov) => (
                <li key={prov} className="flex items-center justify-between">
                  <span className="text-[#E6EDF3]">{prov}</span>
                  <span className="text-[#10B981]">READY</span>
                </li>
              ))
            ) : (
              <li className="text-[#64748B]">No provider metadata reported.</li>
            )}
          </ul>
          <div className="font-mono-tabular mt-2 border-t border-[#232A34] pt-1.5 text-[11px] text-[#94A3B8]">
            Router: {health ? (health.onnx_available ? "ONNX + Semantic" : "Semantic Fallback") : "--"} · Qdrant: {health?.qdrant_collection ?? "--"}
          </div>
        </div>

        {/* Semantic Cache Hit Rate */}
        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-1.5">
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">Semantic Cache Hit Rate</h2>
            <span className="font-mono-tabular text-[12px] text-[#10B981]">SQLite</span>
          </div>
          <div className="font-mono-tabular mt-2 text-[22px] font-semibold text-[#E6EDF3]">
            {cacheHitRatePct === "--" ? "--" : `${cacheHitRatePct}%`}
          </div>
          <dl className="font-mono-tabular mt-2 grid grid-cols-2 gap-2 border-t border-[#232A34] pt-1.5 text-[12px]">
            <div>
              <dt className="text-[#94A3B8]">Hits / Total</dt>
              <dd className="text-[#E6EDF3]">
                {metrics ? `${metrics.cache_hits} / ${metrics.total_requests}` : "--"}
              </dd>
            </div>
            <div className="text-right">
              <dt className="text-[#94A3B8]">Failovers</dt>
              <dd className="text-[#F59E0B]">{metrics ? metrics.failovers : "--"}</dd>
            </div>
          </dl>
        </div>

        {/* Latency Breakdown */}
        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-1.5">
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">Latency Breakdown</h2>
            <span className="font-mono-tabular text-[12px] text-[#38BDF8]">Pre vs Total</span>
          </div>
          <div className="font-mono-tabular mt-2 flex items-baseline gap-3">
            <span className="text-[22px] font-semibold text-[#10B981]">
              {metrics?.avg_pre_router_ms !== undefined
                ? `${metrics.avg_pre_router_ms.toFixed(2)} ms`
                : "--"}
            </span>
            <span className="text-[12px] text-[#94A3B8]">pre-router avg</span>
          </div>
          <dl className="font-mono-tabular mt-2 grid grid-cols-2 gap-2 border-t border-[#232A34] pt-1.5 text-[12px]">
            <div>
              <dt className="text-[#94A3B8]">Total Avg</dt>
              <dd className="text-[#E6EDF3]">
                {metrics ? `${metrics.avg_latency_ms.toFixed(1)} ms` : "--"}
              </dd>
            </div>
            <div className="text-right">
              <dt className="text-[#94A3B8]">Tokens (In/Out)</dt>
              <dd className="text-[#E6EDF3]">
                {metrics ? `${metrics.total_input_tokens}/${metrics.total_output_tokens}` : "--"}
              </dd>
            </div>
          </dl>
        </div>

        {/* Cost Savings vs Always-Large Baseline */}
        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-1.5">
            <h2 className="text-[13px] font-semibold text-[#E6EDF3]">
              Cost Savings vs Frontier Baseline
            </h2>
            <span className="font-mono-tabular text-[12px] text-[#10B981]">USD</span>
          </div>
          <div className="font-mono-tabular mt-2 text-[22px] font-semibold text-[#10B981]">
            {metrics?.cost_savings_pct !== undefined
              ? `${metrics.cost_savings_pct.toFixed(1)}%`
              : "--"}
          </div>
          <dl className="font-mono-tabular mt-2 grid grid-cols-2 gap-2 border-t border-[#232A34] pt-1.5 text-[12px]">
            <div>
              <dt className="text-[#94A3B8]">Actual Spend</dt>
              <dd className="text-[#E6EDF3]">
                {metrics ? `$${metrics.total_cost_usd.toFixed(6)}` : "--"}
              </dd>
            </div>
            <div className="text-right">
              <dt className="text-[#94A3B8]">Always-Large</dt>
              <dd className="text-[#94A3B8]">
                {metrics?.frontier_baseline_cost_usd !== undefined
                  ? `$${metrics.frontier_baseline_cost_usd.toFixed(6)}`
                  : "--"}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      {/* Charts Row: Domain Routing Distribution & Latency Breakdown */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
            <h2 className="text-[14px] font-semibold text-[#E6EDF3]">
              Domain Routing Distribution
            </h2>
            <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
              {domainEntries.reduce((acc, d) => acc + d.count, 0)} spans
            </span>
          </div>

          <div className="mt-3 h-56 w-full">
            {mounted && domainEntries.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={domainEntries} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#1E2530" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="domain"
                    tick={{ fill: "#94A3B8", fontSize: 11 }}
                    axisLine={{ stroke: "#232A34" }}
                    tickLine={false}
                  />
                  <YAxis
                    allowDecimals={false}
                    tick={{ fill: "#94A3B8", fontSize: 11 }}
                    axisLine={{ stroke: "#232A34" }}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0D1014",
                      border: "1px solid #3B4758",
                      color: "#E6EDF3",
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="count" isAnimationActive={false}>
                    {domainEntries.map((entry) => (
                      <Cell key={entry.domain} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center border border-[#232A34] bg-[#0D1014] text-[12px] text-[#64748B]">
                No domain routing spans recorded yet.
              </div>
            )}
          </div>
        </div>

        <div className="border border-[#232A34] bg-[#111419] p-3">
          <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
            <h2 className="text-[14px] font-semibold text-[#E6EDF3]">
              Pre-Router vs Total Latency (ms)
            </h2>
            <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
              design target: pre-router &lt;15 ms
            </span>
          </div>

          <div className="mt-3 h-56 w-full">
            {mounted && latencyChartData.length > 0 && (metrics?.total_requests ?? 0) > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={latencyChartData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#1E2530" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="stage"
                    tick={{ fill: "#94A3B8", fontSize: 12 }}
                    axisLine={{ stroke: "#232A34" }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: "#94A3B8", fontSize: 11 }}
                    axisLine={{ stroke: "#232A34" }}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0D1014",
                      border: "1px solid #3B4758",
                      color: "#E6EDF3",
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="ms" isAnimationActive={false}>
                    {latencyChartData.map((entry) => (
                      <Cell key={entry.stage} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center border border-[#232A34] bg-[#0D1014] text-[12px] text-[#64748B]">
                Execute queries to populate latency telemetry.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* LinUCB Contextual Bandit Arm Weights & Rewards */}
      <div className="border border-[#232A34] bg-[#111419] p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-semibold text-[#E6EDF3]">
            LinUCB Contextual Bandit Arms &amp; Learned Weights
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            Score = lambda * quality_reward - normalized_cost
          </span>
        </div>

        <div className="mt-2 overflow-x-auto instrument-scroll">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[#232A34] text-[#94A3B8]">
                <th className="py-1.5 pr-4 font-medium">Arm</th>
                <th className="py-1.5 pr-4 text-right font-medium">Pulls</th>
                <th className="py-1.5 pr-4 text-right font-medium">Total Reward</th>
                <th className="py-1.5 pr-4 text-right font-medium">Avg Score</th>
                <th className="py-1.5 pr-4 text-right font-medium">Total Cost</th>
                <th className="py-1.5 font-medium">
                  Theta Weights [{BANDIT_FEATURE_LABELS.join(", ")}]
                </th>
              </tr>
            </thead>
            <tbody className="font-mono-tabular">
              {metrics?.bandit_arms?.length ? (
                metrics.bandit_arms.map((arm) => (
                  <tr key={arm.arm} className="border-b border-[#181D24]">
                    <td className="py-1.5 pr-4 text-[#E6EDF3]">{arm.arm}</td>
                    <td className="py-1.5 pr-4 text-right text-[#E6EDF3]">{arm.pulls}</td>
                    <td className="py-1.5 pr-4 text-right text-[#94A3B8]">
                      {arm.total_reward !== undefined ? arm.total_reward.toFixed(4) : "--"}
                    </td>
                    <td className="py-1.5 pr-4 text-right text-[#38BDF8]">
                      {arm.avg_score.toFixed(4)}
                    </td>
                    <td className="py-1.5 pr-4 text-right text-[#10B981]">
                      ${arm.total_cost_usd.toFixed(6)}
                    </td>
                    <td className="py-1.5 text-[#94A3B8]">
                      {arm.weights
                        ? `[${arm.weights.map((w) => w.toFixed(3)).join(", ")}]`
                        : "--"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} className="py-3 text-[#64748B]">
                    No bandit arms available.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Recent OTel GenAI Spans */}
      <div className="border border-[#232A34] bg-[#111419] p-3">
        <div className="flex items-center justify-between border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-semibold text-[#E6EDF3]">
            Recent OTel GenAI Spans (traces.db)
          </h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {metrics?.recent_spans.length ?? 0} latest
          </span>
        </div>

        <div className="mt-2 overflow-x-auto instrument-scroll">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[#232A34] text-[#94A3B8]">
                <th className="py-1.5 pr-3 font-medium">Span</th>
                <th className="py-1.5 pr-3 font-medium">Provider</th>
                <th className="py-1.5 pr-3 font-medium">Model</th>
                <th className="py-1.5 pr-3 text-right font-medium">In / Out</th>
                <th className="py-1.5 pr-3 text-right font-medium">Latency</th>
                <th className="py-1.5 text-right font-medium">Cost USD</th>
              </tr>
            </thead>
            <tbody className="font-mono-tabular">
              {metrics?.recent_spans?.length ? (
                metrics.recent_spans.map((sp) => (
                  <tr key={sp.span_id} className="border-b border-[#181D24]">
                    <td className="py-1.5 pr-3 text-[#E6EDF3]">{sp.name}</td>
                    <td className="py-1.5 pr-3 text-[#94A3B8]">{sp.gen_ai_system ?? "--"}</td>
                    <td className="py-1.5 pr-3 text-[#38BDF8]">{sp.gen_ai_request_model ?? "--"}</td>
                    <td className="py-1.5 pr-3 text-right text-[#E6EDF3]">
                      {sp.input_tokens ?? 0} / {sp.output_tokens ?? 0}
                    </td>
                    <td className="py-1.5 pr-3 text-right text-[#E6EDF3]">
                      {sp.latency_ms !== null ? `${sp.latency_ms.toFixed(1)} ms` : "--"}
                    </td>
                    <td className="py-1.5 text-right text-[#10B981]">
                      {sp.cost_usd !== null ? `$${sp.cost_usd.toFixed(6)}` : "--"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} className="py-3 text-[#64748B]">
                    No OTel GenAI spans persisted yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
