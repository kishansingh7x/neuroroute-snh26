"use client";

import { useMemo, useState } from "react";

import {
  BarList,
  DashHeader,
  MiniBars,
  Panel,
  SelectKey,
  Sparkline,
  Tile,
  compare,
  domainLabel,
  downloadText,
  formatMs,
  formatUsd,
  percentile,
} from "@/components/DashboardParts";
import { BANDIT_FEATURE_LABELS } from "@/lib/config";
import type { HealthResponse, MetricsResponse, OtelSpanRow } from "@/lib/types";

interface SystemDashboardProps {
  health: HealthResponse | null;
  metrics: MetricsResponse | null;
  healthError: string | null;
  lastUpdatedAt: string | null;
  onRefresh: () => void;
}

interface SpanView {
  row: OtelSpanRow;
  provider: string;
  domain: string | null;
  preRouterMs: number | null;
  cacheHit: boolean;
  tokens: number;
}

function readSpan(row: OtelSpanRow): SpanView {
  let attrs: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(row.attributes_json);
    if (parsed && typeof parsed === "object") attrs = parsed as Record<string, unknown>;
  } catch {
    // A span with unreadable attributes still shows its typed columns.
  }
  const pre = attrs["neuroroute.pre_router_ms"];
  const domain = attrs["neuroroute.domain"];
  return {
    row,
    provider: row.gen_ai_system ?? "local",
    domain: typeof domain === "string" ? domain : null,
    preRouterMs: typeof pre === "number" ? pre : null,
    cacheHit: attrs["cache_hit"] === true,
    tokens: (row.input_tokens ?? 0) + (row.output_tokens ?? 0),
  };
}

const dash = (v: number | null, f: (n: number) => string) => (v === null ? "--" : f(v));

export function SystemDashboard({ health, metrics, healthError, lastUpdatedAt, onRefresh }: SystemDashboardProps) {
  const [provider, setProvider] = useState<string>("all");

  // Oldest first, so lines read left to right in time.
  const spans = useMemo(
    () => [...(metrics?.recent_spans ?? [])].sort((a, b) => a.created_at - b.created_at).map(readSpan),
    [metrics],
  );
  const providerOptions = useMemo(() => [...new Set(spans.map((s) => s.provider))].sort(), [spans]);
  const activeProvider = provider !== "all" && !providerOptions.includes(provider) ? "all" : provider;
  const windowed = activeProvider === "all" ? spans : spans.filter((s) => s.provider === activeProvider);

  const latencies = windowed.map((s) => s.row.latency_ms).filter((v): v is number => v !== null);
  const preRouter = windowed.map((s) => s.preRouterMs).filter((v): v is number => v !== null);
  const costs = windowed.map((s) => s.row.cost_usd ?? 0);
  const tokens = windowed.map((s) => s.tokens);
  const runningHitRate = windowed.map((_, i) => (windowed.slice(0, i + 1).filter((s) => s.cacheHit).length / (i + 1)) * 100);
  const recentHits = windowed.filter((s) => s.cacheHit).length;

  const total = metrics?.total_requests ?? 0;
  const hitRate = metrics && total > 0 ? (metrics.cache_hits / total) * 100 : null;
  const tokenTotal = metrics ? metrics.total_input_tokens + metrics.total_output_tokens : null;
  const domains = Object.entries(metrics?.domain_distribution ?? {}).sort((a, b) => b[1] - a[1]);
  const domainTotal = domains.reduce((acc, [, n]) => acc + n, 0);
  const providers = Object.entries(metrics?.provider_breakdown ?? {}).sort((a, b) => b[1].requests - a[1].requests);
  const arms = metrics?.bandit_arms ?? [];
  const windowLabel = `last ${windowed.length} span${windowed.length === 1 ? "" : "s"}${activeProvider === "all" ? "" : ` from ${activeProvider}`}`;

  const exportJson = () => {
    if (!metrics) return;
    downloadText(
      `neuroroute-metrics-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`,
      JSON.stringify({ health, metrics }, null, 2),
      "application/json",
    );
  };

  return (
    <section aria-label="System telemetry" className="dash shell flex flex-col gap-(--gap-fluid) pb-[clamp(40px,2rem+3vw,96px)]">
      <DashHeader
        title="Telemetry"
        sub={
          <>
            Live from GET /v1/health and GET /v1/metrics. Totals cover every recorded request; lines and recent figures
            cover the {windowLabel}.
          </>
        }
      >
        <SelectKey
          id="telemetry-provider"
          label="Provider"
          value={activeProvider}
          onChange={setProvider}
          options={[{ value: "all", label: "All providers" }, ...providerOptions.map((p) => ({ value: p, label: p }))]}
        />
        <span className="font-mono-tabular text-[12px] text-(--color-muted)">Last sync {lastUpdatedAt ?? "--"}</span>
        <span className="ml-auto flex gap-2">
          <button type="button" onClick={onRefresh} className="key key--sm">
            Refresh
          </button>
          <button type="button" onClick={exportJson} disabled={!metrics} className="key key--sm">
            Export JSON
          </button>
        </span>
      </DashHeader>

      {healthError && (
        <p role="alert" className="cut border border-(--color-error) bg-(--color-paper) px-3 py-2 text-[13px] text-(--color-error)">
          Backend unreachable: <span className="text-(--color-ink)">{healthError}</span>
        </p>
      )}

      <div className="flex flex-col gap-3">
        <h3 className="panel-title">Key metrics</h3>
        <div className="tile-grid tile-grid--six">
          <Tile
            label="Requests"
            value={metrics ? total.toLocaleString("en-US") : "--"}
            sub={domains.length ? `across ${domains.length} domains` : "all recorded requests"}
            viz={
              domains.length > 1 ? (
                <MiniBars values={domains.map(([, n]) => n)} active={0} label={`Requests per domain, ${domainLabel(domains[0][0])} most`} />
              ) : undefined
            }
            cells={[
              { label: "Providers live", value: health ? health.providers.length : "--" },
              { label: "Failovers", value: metrics ? metrics.failovers : "--" },
              { label: "Bandit pulls", value: metrics ? arms.reduce((acc, a) => acc + a.pulls, 0) : "--" },
              { label: "Recent spans", value: windowed.length },
            ]}
          />
          <Tile
            label="Average latency"
            value={metrics ? formatMs(metrics.avg_latency_ms) : "--"}
            sub="end to end, all requests"
            viz={<Sparkline values={latencies} label={`Latency over the ${windowLabel}`} />}
            cells={[
              { label: "Recent p50", value: dash(percentile(latencies, 50), formatMs) },
              { label: "Recent p95", value: dash(percentile(latencies, 95), formatMs) },
              { label: "Fastest recent", value: dash(latencies.length ? Math.min(...latencies) : null, formatMs) },
              { label: "Slowest recent", value: dash(latencies.length ? Math.max(...latencies) : null, formatMs) },
            ]}
          />
          <Tile
            label="Router decision"
            value={metrics?.avg_pre_router_ms !== undefined ? formatMs(metrics.avg_pre_router_ms) : "--"}
            sub={health ? `${health.onnx_available ? "ONNX" : "Semantic"} router, average` : "average"}
            viz={<Sparkline values={preRouter} label={`Router decision time over the ${windowLabel}`} />}
            cells={[
              { label: "Recent p50", value: dash(percentile(preRouter, 50), formatMs) },
              { label: "Recent p95", value: dash(percentile(preRouter, 95), formatMs) },
              { label: "Fastest recent", value: dash(preRouter.length ? Math.min(...preRouter) : null, formatMs) },
              { label: "Slowest recent", value: dash(preRouter.length ? Math.max(...preRouter) : null, formatMs) },
            ]}
          />
          <Tile
            label="Spend"
            value={metrics ? formatUsd(metrics.total_cost_usd) : "--"}
            delta={
              metrics?.frontier_baseline_cost_usd !== undefined
                ? compare(metrics.total_cost_usd, metrics.frontier_baseline_cost_usd, "rel", "lower")
                : undefined
            }
            sub={metrics?.frontier_baseline_model ? `vs ${metrics.frontier_baseline_model} on every request` : "all requests"}
            viz={<Sparkline values={costs} label={`Cost per span over the ${windowLabel}`} />}
            cells={[
              { label: "Frontier baseline", value: dash(metrics?.frontier_baseline_cost_usd ?? null, formatUsd) },
              { label: "Saved", value: dash(metrics?.cost_savings_usd ?? null, formatUsd) },
              { label: "Per request", value: dash(metrics && total > 0 ? metrics.total_cost_usd / total : null, formatUsd) },
              { label: "Recent spend", value: formatUsd(costs.reduce((a, b) => a + b, 0)) },
            ]}
          />
          <Tile
            label="Cache hit rate"
            value={dash(hitRate, (v) => `${v.toFixed(1)}%`)}
            sub={metrics ? `${metrics.cache_hits} of ${total} requests answered from cache` : "semantic cache"}
            viz={<Sparkline values={runningHitRate} label={`Running cache hit rate over the ${windowLabel}`} />}
            cells={[
              { label: "Hits", value: metrics ? metrics.cache_hits : "--" },
              { label: "Misses", value: metrics ? total - metrics.cache_hits : "--" },
              { label: "Recent hits", value: `${recentHits} of ${windowed.length}` },
              { label: "Recent rate", value: windowed.length ? `${((recentHits / windowed.length) * 100).toFixed(1)}%` : "--" },
            ]}
          />
          <Tile
            label="Tokens"
            value={dash(tokenTotal, (v) => v.toLocaleString("en-US"))}
            sub="input and output, all requests"
            viz={<Sparkline values={tokens} label={`Tokens per span over the ${windowLabel}`} />}
            cells={[
              { label: "Input", value: metrics ? metrics.total_input_tokens.toLocaleString("en-US") : "--" },
              { label: "Output", value: metrics ? metrics.total_output_tokens.toLocaleString("en-US") : "--" },
              { label: "Per request", value: dash(tokenTotal !== null && total > 0 ? tokenTotal / total : null, (v) => v.toFixed(0)) },
              { label: "Recent", value: tokens.reduce((a, b) => a + b, 0).toLocaleString("en-US") },
            ]}
          />
        </div>
      </div>

      <div className="flex flex-col gap-3">
        <h3 className="panel-title">Breakdowns</h3>
        <div className="panel-grid panel-grid--three">
          <Panel title="Routes by domain" meta={`${domainTotal} routed`}>
            {domains.length ? (
              <BarList
                rows={domains.map(([d, n], i) => ({
                  key: d,
                  label: domainLabel(d),
                  value: n,
                  display: `${n} (${((n / (domainTotal || 1)) * 100).toFixed(0)}%)`,
                  active: i === 0,
                  title: d,
                }))}
              />
            ) : (
              <p className="text-[12px] text-(--color-muted)">No routed requests recorded yet.</p>
            )}
          </Panel>
          <Panel title="Requests by provider" meta={providers.length ? `${providers.length} serving` : undefined}>
            {providers.length ? (
              <BarList
                rows={providers.map(([p, b], i) => ({
                  key: p,
                  label: p,
                  value: b.requests,
                  display: `${b.requests}`,
                  active: i === 0,
                  title: `${p}: ${formatUsd(b.cost_usd)}, ${b.failovers} failovers`,
                }))}
              />
            ) : (
              <p className="text-[12px] text-(--color-muted)">No provider breakdown reported.</p>
            )}
          </Panel>
          <Panel title="Bandit arms" meta="LinUCB pulls">
            {arms.length ? (
              <BarList
                rows={arms.map((a) => ({
                  key: a.arm,
                  label: a.arm,
                  value: a.pulls,
                  display: `${a.pulls}`,
                  active: a.pulls === Math.max(...arms.map((x) => x.pulls)) && a.pulls > 0,
                  title: `avg score ${a.avg_score.toFixed(4)}, ${formatUsd(a.total_cost_usd)}`,
                }))}
              />
            ) : (
              <p className="text-[12px] text-(--color-muted)">No bandit arms available.</p>
            )}
          </Panel>
        </div>
      </div>

      <Panel title="Bandit arm weights" meta="score = lambda × quality − normalized cost">
        <div className="table-scroll -mx-(--pad-panel) px-(--pad-panel)">
          <table className="font-mono-tabular w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-(--color-rule) text-(--color-muted)">
                <th scope="col" className="bg-(--color-paper) py-1.5 pr-4 font-medium">Arm</th>
                <th scope="col" className="py-1.5 pr-4 text-right font-medium">Pulls</th>
                <th scope="col" className="py-1.5 pr-4 text-right font-medium">Reward</th>
                <th scope="col" className="py-1.5 pr-4 text-right font-medium">Avg score</th>
                <th scope="col" className="py-1.5 pr-4 text-right font-medium">Cost</th>
                <th scope="col" className="whitespace-nowrap py-1.5 font-medium">Weights [{BANDIT_FEATURE_LABELS.join(", ")}]</th>
              </tr>
            </thead>
            <tbody>
              {arms.length ? (
                arms.map((arm) => (
                  <tr key={arm.arm} className="border-b border-(--color-rule) bg-(--color-paper) last:border-b-0">
                    <th scope="row" className="whitespace-nowrap py-1.5 pr-4 font-normal text-(--color-ink)">{arm.arm}</th>
                    <td className="py-1.5 pr-4 text-right text-(--color-ink)">{arm.pulls}</td>
                    <td className="py-1.5 pr-4 text-right text-(--color-ink-2)">
                      {arm.total_reward !== undefined ? arm.total_reward.toFixed(4) : "--"}
                    </td>
                    <td className="py-1.5 pr-4 text-right text-(--color-ink-2)">{arm.avg_score.toFixed(4)}</td>
                    <td className="py-1.5 pr-4 text-right text-(--color-ink)">{formatUsd(arm.total_cost_usd)}</td>
                    <td className="whitespace-nowrap py-1.5 text-(--color-ink-2)">
                      {arm.weights ? `[${arm.weights.map((w) => w.toFixed(3)).join(", ")}]` : "--"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} className="py-3 text-(--color-muted)">
                    No bandit arms available.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel title="Recent spans" meta={windowLabel}>
        <div className="table-scroll -mx-(--pad-panel) px-(--pad-panel)">
          <table className="font-mono-tabular w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-(--color-rule) text-(--color-muted)">
                <th scope="col" className="bg-(--color-paper) py-1.5 pr-3 font-medium">Span</th>
                <th scope="col" className="py-1.5 pr-3 font-medium">Provider</th>
                <th scope="col" className="py-1.5 pr-3 font-medium">Model</th>
                <th scope="col" className="py-1.5 pr-3 font-medium">Domain</th>
                <th scope="col" className="whitespace-nowrap py-1.5 pr-3 text-right font-medium">In / Out</th>
                <th scope="col" className="py-1.5 pr-3 text-right font-medium">Latency</th>
                <th scope="col" className="py-1.5 text-right font-medium">Cost</th>
              </tr>
            </thead>
            <tbody>
              {windowed.length ? (
                [...windowed].reverse().map(({ row, provider: p, domain: d, cacheHit }) => (
                  <tr key={row.span_id} className="border-b border-(--color-rule) bg-(--color-paper) last:border-b-0">
                    <th scope="row" className="whitespace-nowrap py-1.5 pr-3 font-normal text-(--color-ink)">
                      {row.name}
                      {cacheHit && <span className="ml-2 text-(--color-accent)">cache</span>}
                    </th>
                    <td className="whitespace-nowrap py-1.5 pr-3 text-(--color-ink-2)">{p}</td>
                    <td className="whitespace-nowrap py-1.5 pr-3 text-(--color-ink-2)">{row.gen_ai_request_model ?? "--"}</td>
                    <td className="whitespace-nowrap py-1.5 pr-3 text-(--color-ink-2)">{d ?? "--"}</td>
                    <td className="whitespace-nowrap py-1.5 pr-3 text-right text-(--color-ink)">
                      {row.input_tokens ?? 0} / {row.output_tokens ?? 0}
                    </td>
                    <td className="whitespace-nowrap py-1.5 pr-3 text-right text-(--color-ink)">
                      {row.latency_ms !== null ? formatMs(row.latency_ms) : "--"}
                    </td>
                    <td className="whitespace-nowrap py-1.5 text-right text-(--color-ink)">
                      {row.cost_usd !== null ? formatUsd(row.cost_usd) : "--"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="py-3 text-(--color-muted)">
                    No OTel GenAI spans persisted yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </Panel>
    </section>
  );
}
