"use client";

import { useEffect, useMemo, useState } from "react";

import {
  BarList,
  DashHeader,
  Delta,
  MiniBars,
  Panel,
  SelectKey,
  Tile,
  compare,
  domainLabel,
  downloadText,
  formatMs,
  formatUsd,
  type DeltaValue,
} from "@/components/DashboardParts";

/**
 * Read-only view of the last published benchmark (frontend/public/benchmark.json).
 * The file is written only by `eval/run_benchmark.py --mode live --publish-ui ...`; this view never
 * computes or fills in results itself (it only compares published figures with each other), and
 * shows an explicit empty state when nothing is published.
 */

interface DomainMetrics {
  count: number;
  graded_count: number;
  accuracy_pct: number | null;
  accuracy_ci95: [number, number] | null;
  error_count: number;
  p50_e2e_ms: number;
  p95_e2e_ms: number;
  p50_pre_router_ms: number;
  escalation_rate_pct: number;
  total_tokens: number;
  total_cost_usd: number;
}

interface ConfigMetrics extends DomainMetrics {
  not_graded_count: number;
  provider_failover_count: number;
  cost_reduction_pct: number;
  cache_hit_rate_pct: number;
  per_domain: Record<string, DomainMetrics>;
}

interface BenchmarkReport {
  metadata: {
    generated_at: string;
    mode: "mock" | "live";
    preset: string;
    allow_failover: boolean;
    test_path: string;
    total_queries: number;
    domains: string[];
    grader: string;
    provenance: {
      git_sha: string;
      git_dirty: boolean;
      test_sha256: string;
      config_sha256: string;
      models: Record<string, string>;
    };
  };
  configurations: Record<string, ConfigMetrics>;
}

const CONFIGS: ReadonlyArray<{ key: string; label: string; short: string }> = [
  { key: "always_large_baseline", label: "Always frontier model", short: "Always frontier" },
  { key: "always_large_with_tools", label: "Frontier + tools, no router", short: "Frontier + tools" },
  { key: "router_only", label: "Router only", short: "Router only" },
  { key: "router_plus_tools", label: "Router + tools", short: "Router + tools" },
  { key: "full_neuroroute", label: "Full NeuroRoute", short: "Full NeuroRoute" },
];
const BASELINE = "always_large_baseline";
const FEATURED = "full_neuroroute";

interface MetricDef {
  id: string;
  label: string;
  get: (m: DomainMetrics) => number | null;
  format: (v: number) => string;
  kind: "pts" | "rel" | "abs";
  better: "higher" | "lower" | null;
}

const METRICS: readonly MetricDef[] = [
  { id: "acc", label: "Accuracy", get: (m) => m.accuracy_pct, format: (v) => `${v.toFixed(1)}%`, kind: "pts", better: "higher" },
  { id: "cost", label: "Cost for the split", get: (m) => m.total_cost_usd, format: formatUsd, kind: "rel", better: "lower" },
  { id: "p50", label: "P50 latency, end to end", get: (m) => m.p50_e2e_ms, format: formatMs, kind: "rel", better: "lower" },
  { id: "p95", label: "P95 latency, end to end", get: (m) => m.p95_e2e_ms, format: formatMs, kind: "rel", better: "lower" },
  // Configurations without a router report 0 here; that is "no router", not a 0 ms router.
  { id: "pre", label: "Router decision, p50", get: (m) => (m.p50_pre_router_ms > 0 ? m.p50_pre_router_ms : null), format: formatMs, kind: "rel", better: "lower" },
  { id: "esc", label: "Escalation rate", get: (m) => m.escalation_rate_pct, format: (v) => `${v.toFixed(1)}%`, kind: "pts", better: null },
  { id: "err", label: "Provider errors", get: (m) => m.error_count, format: (v) => v.toLocaleString("en-US"), kind: "abs", better: "lower" },
  { id: "tok", label: "Tokens used", get: (m) => m.total_tokens, format: (v) => v.toLocaleString("en-US"), kind: "abs", better: "lower" },
];

type LoadState =
  | { kind: "loading" }
  | { kind: "missing" }
  | { kind: "error"; message: string }
  | { kind: "ready"; report: BenchmarkReport };

function formatAccuracy(m: DomainMetrics): string {
  if (m.accuracy_pct === null) return "not graded";
  const ci = m.accuracy_ci95 ? ` [${m.accuracy_ci95[0].toFixed(1)}–${m.accuracy_ci95[1].toFixed(1)}]` : "";
  return `${m.accuracy_pct.toFixed(1)}%${ci}`;
}

function relDelta(m: DomainMetrics, base: DomainMetrics): DeltaValue | null {
  return compare(m.total_cost_usd, base.total_cost_usd, "rel", "lower");
}

export function BenchmarkView() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  const [selected, setSelected] = useState<string>(FEATURED);
  const [domain, setDomain] = useState<string>("all");

  useEffect(() => {
    const controller = new AbortController();
    fetch("/benchmark.json", { signal: controller.signal, cache: "no-store" })
      .then(async (res) => {
        if (res.status === 404) {
          setState({ kind: "missing" });
          return;
        }
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        setState({ kind: "ready", report: (await res.json()) as BenchmarkReport });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setState({ kind: "error", message: err instanceof Error ? err.message : String(err) });
      });
    return () => controller.abort();
  }, []);

  const report = state.kind === "ready" ? state.report : null;

  // The figures for the chosen scope: whole split, or one domain.
  const rows = useMemo(() => {
    if (!report) return [];
    return CONFIGS.filter((c) => report.configurations[c.key]).map((c) => {
      const cfg = report.configurations[c.key];
      const m: DomainMetrics | undefined = domain === "all" ? cfg : cfg.per_domain[domain];
      return { ...c, m: m ?? null };
    });
  }, [report, domain]);

  if (state.kind === "loading") {
    return <p className="shell py-10 text-[14px] text-(--color-ink-2)">Loading benchmark report…</p>;
  }

  if (state.kind !== "ready" || !report || rows.length === 0) {
    return (
      <section aria-label="Benchmark report" className="shell py-10">
        <div className="cut border border-(--color-rule) bg-(--color-paper) p-(--pad-panel)">
          <h2 className="panel-title">No benchmark published</h2>
          <p className="mt-2 max-w-[72ch] text-[14px] leading-relaxed text-(--color-ink-2)">
            {state.kind === "error"
              ? `The report could not be read (${state.message}).`
              : "This view shows only results produced by the evaluation harness against live providers."}{" "}
            Publish one with:
          </p>
          <pre className="font-mono-tabular mt-2 overflow-x-auto border border-(--color-rule) bg-(--color-paper-2) p-2 text-[12px] text-(--color-ink)">
            python -m eval.run_benchmark --mode live --no-failover --publish-md docs/Benchmarks.md --publish-ui
            frontend/public/benchmark.json
          </pre>
        </div>
      </section>
    );
  }

  const meta = report.metadata;
  const prov = meta.provenance;
  const current = rows.find((r) => r.key === selected) ?? rows[rows.length - 1];
  const reference = rows.find((r) => r.key === (selected === BASELINE ? FEATURED : BASELINE)) ?? null;
  const others = rows.filter((r) => r.key !== current.key);
  const activeIndex = rows.findIndex((r) => r.key === current.key);
  const scopeLabel = domain === "all" ? "all domains" : domainLabel(domain);
  const gradedDomains = meta.domains.filter((d) => rows.some((r) => report.configurations[r.key].per_domain[d]?.accuracy_pct != null));
  const ungradedDomains = meta.domains.filter((d) => !gradedDomains.includes(d));

  const exportCsv = () => {
    const header = ["configuration", "scope", "accuracy_pct", "ci95_low", "ci95_high", "graded", "count", "errors", "p50_e2e_ms", "p95_e2e_ms", "p50_pre_router_ms", "escalation_pct", "tokens", "cost_usd"];
    const lines = rows.map(({ key, m }) =>
      [
        key,
        domain,
        m?.accuracy_pct ?? "",
        m?.accuracy_ci95?.[0] ?? "",
        m?.accuracy_ci95?.[1] ?? "",
        m?.graded_count ?? "",
        m?.count ?? "",
        m?.error_count ?? "",
        m?.p50_e2e_ms ?? "",
        m?.p95_e2e_ms ?? "",
        m?.p50_pre_router_ms ?? "",
        m?.escalation_rate_pct ?? "",
        m?.total_tokens ?? "",
        m?.total_cost_usd ?? "",
      ].join(","),
    );
    downloadText(`neuroroute-benchmark-${domain}-${meta.generated_at.slice(0, 10)}.csv`, [header.join(","), ...lines].join("\n"), "text/csv");
  };

  return (
    <section aria-label="Benchmark report" className="dash shell flex flex-col gap-(--gap-fluid) pb-[clamp(40px,2rem+3vw,96px)]">
      <DashHeader
        title="Benchmark"
        sub={
          <>
            Five configurations on the held-out test split, {meta.total_queries} queries, {meta.mode} providers, {meta.preset}{" "}
            preset, failover {meta.allow_failover ? "allowed" : "off"}
          </>
        }
      >
        <SelectKey
          id="bench-config"
          label="Configuration"
          value={current.key}
          onChange={setSelected}
          options={rows.map((r) => ({ value: r.key, label: r.label }))}
        />
        <SelectKey
          id="bench-domain"
          label="Domain"
          value={domain}
          onChange={setDomain}
          options={[{ value: "all", label: "All domains" }, ...meta.domains.map((d) => ({ value: d, label: domainLabel(d) }))]}
        />
        <button type="button" onClick={exportCsv} className="key key--sm ml-auto">
          <svg aria-hidden width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
            <path d="M8 2.5v8M4.5 7L8 10.5 11.5 7M3 13.5h10" />
          </svg>
          Export CSV
        </button>
      </DashHeader>

      {meta.mode === "mock" && (
        <p className="border-l-2 border-(--color-accent) pl-2 text-[13px] text-(--color-accent)">
          Mock run: answers are transport echoes, so accuracy and cost say nothing about quality.
        </p>
      )}

      <div className="flex flex-col gap-3">
        <h3 className="panel-title">
          Key metrics, {current.label}, {scopeLabel}
        </h3>
        <div className="tile-grid tile-grid--eight">
          {METRICS.map((def) => {
            const v = current.m ? def.get(current.m) : null;
            const refV = reference?.m ? def.get(reference.m) : null;
            return (
              <Tile
                key={def.id}
                label={def.label}
                value={v === null ? (def.id === "acc" ? "Not graded" : def.id === "pre" ? "No router" : "--") : def.format(v)}
                delta={v === null || refV === null ? undefined : compare(v, refV, def.kind, def.better)}
                sub={
                  !reference
                    ? undefined
                    : v !== null && refV === null
                      ? `not measured for ${reference.short}`
                      : `vs ${reference.short}${def.id === "acc" && current.m?.accuracy_ci95 ? `, 95% CI ${current.m.accuracy_ci95[0].toFixed(1)}–${current.m.accuracy_ci95[1].toFixed(1)}` : ""}`
                }
                viz={
                  <MiniBars
                    values={rows.map((r) => (r.m ? def.get(r.m) : null))}
                    active={activeIndex}
                    label={`${def.label} for all five configurations, ${current.short} highlighted`}
                  />
                }
                cells={others.map((o) => {
                  const ov = o.m ? def.get(o.m) : null;
                  return {
                    label: `vs ${o.short}`,
                    title: ov === null ? `${o.label}: not measured` : `${o.label}: ${def.format(ov)}`,
                    value: v === null ? <span className="text-(--color-muted)">n/a</span> : <Delta delta={compare(v, ov, def.kind, def.better)} />,
                  };
                })}
              />
            );
          })}
        </div>
      </div>

      <div className="flex flex-col gap-3">
        <h3 className="panel-title">Breakdowns</h3>
        <div className={`panel-grid ${gradedDomains.length + 1 === 3 ? "panel-grid--three" : "panel-grid--four"}`}>
          {gradedDomains.map((d) => (
            <Panel key={d} title={`Accuracy, ${domainLabel(d)}`} meta={d}>
              <BarList
                max={100}
                rows={rows.map((r) => {
                  const dm = report.configurations[r.key].per_domain[d];
                  return {
                    key: r.key,
                    label: r.short,
                    value: dm?.accuracy_pct ?? null,
                    display: dm?.accuracy_pct != null ? `${dm.accuracy_pct.toFixed(1)}%` : "not graded",
                    active: r.key === current.key,
                    title: dm ? `${r.label}: ${formatAccuracy(dm)}, ${dm.graded_count} graded` : undefined,
                  };
                })}
              />
            </Panel>
          ))}
          <Panel title={`Cost, ${scopeLabel}`} meta="USD for the split">
            <BarList
              rows={rows.map((r) => ({
                key: r.key,
                label: r.short,
                value: r.m?.total_cost_usd ?? null,
                display: r.m ? formatUsd(r.m.total_cost_usd) : "--",
                active: r.key === current.key,
                title: r.m && rows[0].m ? `${r.label}: ${relDelta(r.m, rows[0].m)?.text ?? "same"} vs always frontier` : undefined,
              }))}
            />
          </Panel>
        </div>
        {ungradedDomains.length > 0 && (
          <p className="text-[12px] text-(--color-muted)">
            {ungradedDomains.map(domainLabel).join(", ")} has no objective answer key, so it is excluded from accuracy.
          </p>
        )}
      </div>

      <Panel title={`All configurations, ${scopeLabel}`} meta={`${current.m?.graded_count ?? 0} of ${current.m?.count ?? 0} graded`}>
        <div className="table-scroll -mx-(--pad-panel) px-(--pad-panel)">
          <table className="font-mono-tabular w-full border-collapse text-[12px]">
            <caption className="sr-only">Accuracy, latency and cost per configuration for {scopeLabel}</caption>
            <thead>
              <tr className="border-b border-(--color-rule) text-left text-(--color-muted)">
                <th scope="col" className="bg-(--color-paper) py-2 pr-3 font-medium">Configuration</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Accuracy [95% CI]</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Graded</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Errors</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">P50 / P95</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Escalation</th>
                <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Cost USD</th>
                <th scope="col" className="whitespace-nowrap py-2 pl-3 text-right font-medium">vs frontier</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ key, label, m }) => (
                <tr key={key} className={`border-b border-(--color-rule) text-(--color-ink) last:border-b-0 ${key === current.key ? "bg-(--color-accent-wash)" : "bg-(--color-paper)"}`}>
                  <th scope="row" className="whitespace-nowrap py-1.5 pr-3 text-left font-normal">
                    {label}
                  </th>
                  {m ? (
                    <>
                      <td className="whitespace-nowrap px-3 py-1.5 text-right">{formatAccuracy(m)}</td>
                      <td className="whitespace-nowrap px-3 py-1.5 text-right">
                        {m.graded_count}/{m.count}
                      </td>
                      <td className={`px-3 py-1.5 text-right ${m.error_count > 0 ? "text-(--color-error)" : ""}`}>{m.error_count}</td>
                      <td className="whitespace-nowrap px-3 py-1.5 text-right">
                        {formatMs(m.p50_e2e_ms)} / {formatMs(m.p95_e2e_ms)}
                      </td>
                      <td className="whitespace-nowrap px-3 py-1.5 text-right">{m.escalation_rate_pct.toFixed(1)}%</td>
                      <td className="whitespace-nowrap px-3 py-1.5 text-right">{m.total_cost_usd.toFixed(4)}</td>
                      <td className="whitespace-nowrap py-1.5 pl-3 text-right">
                        {key === BASELINE || !rows[0].m ? "—" : <Delta delta={relDelta(m, rows[0].m)} />}
                      </td>
                    </>
                  ) : (
                    <td colSpan={7} className="px-3 py-1.5 text-(--color-muted)">
                      not measured
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel title="Provenance" meta={`${meta.generated_at.replace("T", " ").slice(0, 16)} UTC`}>
        <dl className="font-mono-tabular grid grid-cols-[repeat(auto-fill,minmax(min(100%,180px),1fr))] gap-x-4 gap-y-2 text-[12px] text-(--color-ink-2)">
          <div>
            <dt className="text-(--color-muted)">git</dt>
            <dd>
              {prov.git_sha.slice(0, 10)}
              {prov.git_dirty ? " (dirty)" : ""}
            </dd>
          </div>
          <div>
            <dt className="text-(--color-muted)">test sha256</dt>
            <dd>{prov.test_sha256.slice(0, 12)}</dd>
          </div>
          <div>
            <dt className="text-(--color-muted)">config sha256</dt>
            <dd>{prov.config_sha256.slice(0, 12)}</dd>
          </div>
          <div>
            <dt className="text-(--color-muted)">grader</dt>
            <dd>{meta.grader}</dd>
          </div>
        </dl>
        <p className="max-w-[90ch] text-[12px] leading-relaxed text-(--color-muted)">
          Graded from answer text only. Per-query rows and provenance are in{" "}
          <span className="font-mono-tabular">eval/results/{meta.mode}/</span>.
        </p>
      </Panel>
    </section>
  );
}
