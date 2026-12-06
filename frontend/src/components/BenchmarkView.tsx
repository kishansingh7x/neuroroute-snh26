"use client";

import { useEffect, useState } from "react";

/**
 * Read-only view of the last published benchmark (frontend/public/benchmark.json).
 * The file is written only by `eval/run_benchmark.py --mode live --publish-ui ...`; this view never
 * computes or fills in numbers itself, and shows an explicit empty state when nothing is published.
 */

interface DomainMetrics {
  count: number;
  graded_count: number;
  accuracy_pct: number | null;
  accuracy_ci95: [number, number] | null;
  error_count: number;
  p50_e2e_ms: number;
  total_cost_usd: number;
}

interface ConfigMetrics extends DomainMetrics {
  not_graded_count: number;
  provider_failover_count: number;
  p50_pre_router_ms: number;
  p95_e2e_ms: number;
  escalation_rate_pct: number;
  total_tokens: number;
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

const CONFIG_LABELS: ReadonlyArray<[string, string]> = [
  ["always_large_baseline", "Always frontier model"],
  ["always_large_with_tools", "Frontier + tools, no router"],
  ["router_only", "Router only"],
  ["router_plus_tools", "Router + tools"],
  ["full_neuroroute", "Full NeuroRoute"],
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

function formatCostDelta(pct: number): string {
  if (pct === 0) return "—";
  return `${pct > 0 ? "−" : "+"}${Math.abs(pct).toFixed(1)}%`;
}

export function BenchmarkView() {
  const [state, setState] = useState<LoadState>({ kind: "loading" });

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

  if (state.kind === "loading") {
    return <p className="p-4 text-[13px] text-[#94A3B8]">Loading benchmark report…</p>;
  }

  if (state.kind !== "ready") {
    return (
      <section aria-label="Benchmark report" className="m-3 border border-[#232A34] bg-[#111419] p-4">
        <h2 className="text-[14px] font-medium text-[#E6EDF3]">No benchmark published</h2>
        <p className="mt-2 max-w-[72ch] text-[13px] leading-relaxed text-[#94A3B8]">
          {state.kind === "error"
            ? `The report could not be read (${state.message}).`
            : "This view shows only results produced by the evaluation harness against live providers."}{" "}
          Publish one with:
        </p>
        <pre className="mt-2 overflow-x-auto border border-[#232A34] bg-[#0B0D10] p-2 font-mono-tabular text-[12px] text-[#E6EDF3]">
          python -m eval.run_benchmark --mode live --no-failover --publish-md docs/Benchmarks.md --publish-ui
          frontend/public/benchmark.json
        </pre>
      </section>
    );
  }

  const { metadata: meta, configurations } = state.report;
  const prov = meta.provenance;

  return (
    <section aria-label="Benchmark report" className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 instrument-scroll">
      <div className="rounded-md border border-[#232A34] bg-[#111419] p-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#232A34] pb-2">
          <h2 className="text-[14px] font-medium text-[#E6EDF3]">Ablation on held-out test split</h2>
          <span className="font-mono-tabular text-[12px] text-[#94A3B8]">
            {meta.mode} · {meta.total_queries} queries · preset {meta.preset} · failover{" "}
            {meta.allow_failover ? "allowed" : "disabled"}
          </span>
        </div>
        <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 font-mono-tabular text-[12px] text-[#94A3B8] md:grid-cols-4">
          <div>
            <dt className="text-[#64748B]">generated</dt>
            <dd>{meta.generated_at.replace("T", " ").slice(0, 19)} UTC</dd>
          </div>
          <div>
            <dt className="text-[#64748B]">git</dt>
            <dd>
              {prov.git_sha.slice(0, 10)}
              {prov.git_dirty ? " (dirty)" : ""}
            </dd>
          </div>
          <div>
            <dt className="text-[#64748B]">test sha256</dt>
            <dd>{prov.test_sha256.slice(0, 12)}</dd>
          </div>
          <div>
            <dt className="text-[#64748B]">config sha256</dt>
            <dd>{prov.config_sha256.slice(0, 12)}</dd>
          </div>
        </dl>
        {meta.mode === "mock" && (
          <p className="mt-2 border-l-2 border-[#F59E0B] pl-2 text-[12px] text-[#F59E0B]">
            Mock run: answers are transport echoes, so accuracy and cost say nothing about quality.
          </p>
        )}
      </div>

      <div className="overflow-x-auto border border-[#232A34] bg-[#111419]">
        <table className="w-full border-collapse font-mono-tabular text-[12px]">
          <caption className="sr-only">Accuracy, latency and cost per configuration</caption>
          <thead>
            <tr className="border-b border-[#232A34] text-left text-[#64748B]">
              <th scope="col" className="px-3 py-2 font-medium">Configuration</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Accuracy [95% CI]</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Graded</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Errors</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">P50 / P95 E2E ms</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Escalation</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">Cost USD</th>
              <th scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">vs baseline</th>
            </tr>
          </thead>
          <tbody>
            {CONFIG_LABELS.filter(([key]) => configurations[key]).map(([key, label]) => {
              const m = configurations[key];
              return (
                <tr key={key} className="border-b border-[#1E2530] text-[#E6EDF3] last:border-b-0">
                  <th scope="row" className="px-3 py-1.5 text-left font-normal">
                    {label}
                    <span className="ml-2 text-[#64748B]">{key}</span>
                  </th>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">{formatAccuracy(m)}</td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">{m.graded_count}/{m.count}</td>
                  <td className={`px-3 py-1.5 text-right ${m.error_count > 0 ? "text-[#EF4444]" : ""}`}>
                    {m.error_count}
                  </td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">
                    {m.p50_e2e_ms.toFixed(0)} / {m.p95_e2e_ms.toFixed(0)}
                  </td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">{m.escalation_rate_pct.toFixed(1)}%</td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">{m.total_cost_usd.toFixed(4)}</td>
                  <td className="whitespace-nowrap px-3 py-1.5 text-right">{formatCostDelta(m.cost_reduction_pct)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="overflow-x-auto border border-[#232A34] bg-[#111419]">
        <table className="w-full border-collapse font-mono-tabular text-[12px]">
          <caption className="px-3 pt-2 text-left text-[13px] font-medium text-[#E6EDF3]">
            Accuracy by domain
          </caption>
          <thead>
            <tr className="border-b border-[#232A34] text-left text-[#64748B]">
              <th scope="col" className="px-3 py-2 font-medium">Configuration</th>
              {meta.domains.map((d) => (
                <th key={d} scope="col" className="whitespace-nowrap px-3 py-2 text-right font-medium">{d}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {CONFIG_LABELS.filter(([key]) => configurations[key]).map(([key, label]) => (
              <tr key={key} className="border-b border-[#1E2530] text-[#E6EDF3] last:border-b-0">
                <th scope="row" className="px-3 py-1.5 text-left font-normal">{label}</th>
                {meta.domains.map((d) => {
                  const dm = configurations[key].per_domain[d];
                  return (
                    <td key={d} className="whitespace-nowrap px-3 py-1.5 text-right">
                      {dm ? formatAccuracy(dm) : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="max-w-[90ch] text-[12px] leading-relaxed text-[#64748B]">
        Graded by <span className="font-mono-tabular">{meta.grader}</span> from answer text only. Multimodal rows use
        synthetic fixtures without an objective answer and are excluded from accuracy. Per-query rows and provenance
        are in <span className="font-mono-tabular">eval/results/{meta.mode}/</span>.
      </p>
    </section>
  );
}
