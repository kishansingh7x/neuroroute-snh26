"use client";

import type { ReactNode } from "react";

/**
 * Shared pieces for the Benchmark and Telemetry dashboards: metric tiles with a comparison,
 * a 2x2 grid of further comparisons, small inline charts and bar lists. Every figure they draw is
 * passed in by the caller from published or live data; nothing here invents a number.
 */

export type Tone = "good" | "bad" | "neutral";
export type Direction = "up" | "down" | "flat";

export interface DeltaValue {
  text: string;
  dir: Direction;
  tone: Tone;
}

const TONE_CLASS: Record<Tone, string> = {
  good: "text-(--color-success)",
  bad: "text-(--color-error)",
  neutral: "text-(--color-ink-2)",
};

const DOMAIN_LABELS: Record<string, string> = {
  factual_qa: "Factual QA",
  rag_multihop: "Multi-hop RAG",
  multi_hop_rag: "Multi-hop RAG",
  math_symbolic: "Math",
  multimodal_high_risk: "Multimodal",
};

export function domainLabel(id: string): string {
  return DOMAIN_LABELS[id] ?? id;
}

/** Compare a against b. `better` says which way is an improvement; null means neither is. */
export function compare(
  a: number | null,
  b: number | null,
  kind: "pts" | "rel" | "abs" | "ms",
  better: "higher" | "lower" | null,
): DeltaValue | null {
  if (a === null || b === null || Number.isNaN(a) || Number.isNaN(b)) return null;
  let diff: number;
  let text: string;
  if (kind === "rel") {
    if (b === 0) return null;
    diff = ((a - b) / Math.abs(b)) * 100;
    text = `${Math.abs(diff).toFixed(1)}%`;
  } else if (kind === "pts") {
    diff = a - b;
    text = `${Math.abs(diff).toFixed(1)} pts`;
  } else if (kind === "ms") {
    diff = a - b;
    text = formatMs(Math.abs(diff));
  } else {
    diff = a - b;
    text = Math.abs(diff).toLocaleString("en-US");
  }
  const rounded = Math.abs(diff) < 0.05;
  if (rounded) return { text: "same", dir: "flat", tone: "neutral" };
  const dir: Direction = diff > 0 ? "up" : "down";
  const sign = diff > 0 ? "+" : "−";
  const tone: Tone = better === null ? "neutral" : (diff > 0) === (better === "higher") ? "good" : "bad";
  return { text: `${sign}${text}`, dir, tone };
}

export function formatMs(v: number): string {
  if (v >= 1000) return `${(v / 1000).toFixed(2)} s`;
  if (v >= 100) return `${v.toFixed(0)} ms`;
  return `${v.toFixed(1)} ms`;
}

export function formatUsd(v: number): string {
  if (v === 0) return "$0";
  if (v >= 1) return `$${v.toFixed(2)}`;
  if (v >= 0.01) return `$${v.toFixed(4)}`;
  return `$${v.toPrecision(3)}`;
}

export function percentile(values: number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((x, y) => x - y);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export function downloadText(filename: string, text: string, mime: string) {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function Arrow({ dir }: { dir: Direction }) {
  if (dir === "flat") {
    return (
      <svg aria-hidden width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
        <path d="M2 5h6" />
      </svg>
    );
  }
  return (
    <svg aria-hidden width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      {dir === "up" ? <path d="M5 8.5v-7M2 4.5l3-3 3 3" /> : <path d="M5 1.5v7M2 5.5l3 3 3-3" />}
    </svg>
  );
}

export function Delta({ delta, className = "" }: { delta: DeltaValue | null; className?: string }) {
  if (!delta) return <span className={`font-mono-tabular text-(--color-muted) ${className}`}>n/a</span>;
  return (
    <span className={`font-mono-tabular inline-flex items-center gap-1 whitespace-nowrap ${TONE_CLASS[delta.tone]} ${className}`}>
      <Arrow dir={delta.dir} />
      {delta.text}
    </span>
  );
}

export interface TileCell {
  label: string;
  value: ReactNode;
  title?: string;
}

export function Tile({
  label,
  value,
  delta,
  sub,
  viz,
  cells,
}: {
  label: string;
  value: string;
  delta?: DeltaValue | null;
  sub?: string;
  viz?: ReactNode;
  cells?: TileCell[];
}) {
  return (
    <article className="cut flex min-w-0 flex-col gap-3 border border-(--color-rule) bg-(--color-paper) p-(--pad-panel)">
      <h3 className="tile-label">{label}</h3>
      <div className="flex items-end justify-between gap-3">
        <div className="flex min-w-0 flex-col gap-1">
          <span className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
            <span className="tile-figure text-(--color-ink)">{value}</span>
            {delta !== undefined && <Delta delta={delta} className="text-[13px]" />}
          </span>
          {sub && <span className="text-[12px] text-(--color-muted)">{sub}</span>}
        </div>
        {viz && <div className="shrink-0">{viz}</div>}
      </div>
      {cells && cells.length > 0 && (
        <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-(--radius-input) border border-(--color-rule) bg-(--color-rule)">
          {cells.map((c) => (
            <div key={c.label} className="min-w-0 bg-(--color-paper) px-2.5 py-2" title={c.title}>
              <dt className="truncate text-[11px] text-(--color-muted)">{c.label}</dt>
              <dd className="font-mono-tabular mt-0.5 truncate text-[12px] text-(--color-ink)">{c.value}</dd>
            </div>
          ))}
        </dl>
      )}
    </article>
  );
}

/** One column per series member; the selected one in cobalt, the rest in a quiet step. */
export function MiniBars({ values, active, label }: { values: Array<number | null>; active: number; label: string }) {
  const w = 64;
  const h = 32;
  const gap = 3;
  const n = values.length;
  const bw = (w - gap * (n - 1)) / n;
  const max = Math.max(0, ...values.map((v) => v ?? 0)) || 1;
  return (
    <svg role="img" aria-label={label} width={w} height={h} viewBox={`0 0 ${w} ${h}`}>
      {values.map((v, i) => {
        const bh = v === null ? 2 : Math.max(2, (v / max) * h);
        return (
          <rect
            key={i}
            x={i * (bw + gap)}
            y={h - bh}
            width={bw}
            height={bh}
            rx={1.5}
            className={v === null ? "fill-(--color-rule)" : i === active ? "fill-(--color-accent)" : "fill-(--color-glyph-2)"}
          />
        );
      })}
    </svg>
  );
}

/** A line over the recent window, oldest left; the last point is marked. */
export function Sparkline({ values, label }: { values: number[]; label: string }) {
  const w = 96;
  const h = 32;
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const pts = values.map((v, i) => [(i / (values.length - 1)) * (w - 4) + 2, h - 3 - ((v - min) / span) * (h - 6)] as const);
  const d = pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  const [lx, ly] = pts[pts.length - 1];
  return (
    <svg role="img" aria-label={label} width={w} height={h} viewBox={`0 0 ${w} ${h}`} className="overflow-visible">
      <line x1="0" x2={w} y1={h - 0.5} y2={h - 0.5} className="stroke-(--color-rule)" strokeWidth="1" />
      <path d={d} fill="none" className="stroke-(--color-accent)" strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={lx} cy={ly} r="2.5" className="fill-(--color-accent)" />
    </svg>
  );
}

export interface BarRow {
  key: string;
  label: string;
  value: number | null;
  display: string;
  active?: boolean;
  title?: string;
}

/** Ranked or grouped values as thin bars; a null value reads as "not measured", not as zero. */
export function BarList({ rows, max }: { rows: BarRow[]; max?: number }) {
  const top = max ?? (Math.max(0, ...rows.map((r) => r.value ?? 0)) || 1);
  return (
    <ul className="flex flex-col gap-2">
      {rows.map((r) => (
        <li key={r.key} title={r.title} className="grid grid-cols-[minmax(0,38%)_minmax(0,1fr)_auto] items-center gap-3 text-[12px]">
          <span className={`truncate ${r.active ? "font-medium text-(--color-ink)" : "text-(--color-ink-2)"}`}>{r.label}</span>
          <span aria-hidden className="block h-2 overflow-hidden rounded-full bg-(--color-paper-3)">
            {r.value !== null && (
              <span
                className={`block h-full rounded-full ${r.active ? "bg-(--color-accent)" : "bg-(--color-glyph-3)"}`}
                style={{ width: `${Math.max(1.5, (r.value / top) * 100)}%` }}
              />
            )}
          </span>
          <span className={`font-mono-tabular text-right ${r.value === null ? "text-(--color-muted)" : "text-(--color-ink)"}`}>
            {r.display}
          </span>
        </li>
      ))}
    </ul>
  );
}

export function Panel({
  title,
  meta,
  children,
  className = "",
}: {
  title: string;
  meta?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`cut flex min-w-0 flex-col gap-3 border border-(--color-rule) bg-(--color-paper) p-(--pad-panel) ${className}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 border-b border-(--color-rule) pb-2">
        <h3 className="panel-title">{title}</h3>
        {meta && <span className="font-mono-tabular text-[12px] text-(--color-ink-2)">{meta}</span>}
      </div>
      {children}
    </section>
  );
}

export function SelectKey({
  id,
  label,
  value,
  onChange,
  options,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: ReadonlyArray<{ value: string; label: string }>;
}) {
  return (
    <span className="flex min-w-0 items-center gap-2">
      <label htmlFor={id} className="shrink-0 text-[13px] text-(--color-ink-2)">
        {label}
      </label>
      <span className="select-key min-w-0">
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
          {options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <svg aria-hidden width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
          <path d="M3 4.5l3 3 3-3" />
        </svg>
      </span>
    </span>
  );
}

/** The view's title row and the sticky filter bar under the site header. */
export function DashHeader({ title, sub, children }: { title: string; sub: ReactNode; children: ReactNode }) {
  return (
    <>
      <div className="flex flex-col gap-1 pt-[clamp(32px,1.5rem+3vw,72px)]">
        <h2 className="view-title">{title}</h2>
        <p className="max-w-[72ch] text-[14px] text-(--color-ink-2)">{sub}</p>
      </div>
      <div className="sticky-bar -mx-1 flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-(--color-rule) bg-(--color-paper-2) px-1 py-3">
        {children}
      </div>
    </>
  );
}
