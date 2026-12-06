"use client";

import { useEffect, useRef, useState } from "react";

import { API_BASE_URL } from "@/lib/config";
import { startHeroField } from "@/lib/heroField";

interface HeroSectionProps {
  onOpenConsole: () => void;
  onOpenBenchmark: () => void;
}

const SAMPLE_BODY = '{"query":"integrate(x**2, x)","preset":"balanced"}';

export function HeroSection({ onOpenConsole, onOpenBenchmark }: HeroSectionProps) {
  const heroRef = useRef<HTMLElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const legendRef = useRef<HTMLDivElement>(null);
  const copyRef = useRef<HTMLDivElement>(null);
  const [copied, setCopied] = useState(false);

  const command = `curl -N --json '${SAMPLE_BODY}' ${API_BASE_URL || "https://example.com"}/v1/infer`;

  useEffect(() => {
    const hero = heroRef.current;
    const canvas = canvasRef.current;
    if (!hero || !canvas) return;
    let stop = () => {};
    let cancelled = false;
    void document.fonts.ready.then(() => {
      if (cancelled) return;
      stop = startHeroField(hero, canvas, () => [copyRef.current, legendRef.current]);
    });
    return () => {
      cancelled = true;
      stop();
    };
  }, []);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section ref={heroRef} aria-labelledby="hero-title" className="relative isolate overflow-hidden border-b border-(--color-rule) bg-(--color-paper)">
      <canvas ref={canvasRef} aria-hidden className="hero-field absolute inset-0 -z-10 h-full w-full" />
      <div className="shell hero-frame flex items-center">
        <div ref={copyRef} className="flex w-full min-w-0 max-w-[600px] flex-col items-start gap-[clamp(16px,0.75rem+1vw,24px)]">
          <h1 id="hero-title" className="hero-title">
            Queries in, routed answers out.
          </h1>
          <p className="hero-lead max-w-[46ch] leading-snug text-(--color-ink-2)">
            NeuroRoute sends each query to the cheapest model that can answer it.
          </p>
          <div className="flex flex-wrap gap-3">
            <button type="button" onClick={onOpenConsole} className="key key--primary key--lg">
              Run a query
            </button>
            <button type="button" onClick={onOpenBenchmark} className="key key--lg">
              See the benchmark
            </button>
          </div>
          <div className="cut-s flex w-full max-w-[600px] items-stretch overflow-hidden border border-(--color-rule-2) bg-(--color-paper)">
            <code className="font-mono-tabular min-w-0 flex-1 truncate px-4 py-3 text-[13px] text-(--color-ink)" title={command}>
              <span className="mr-2 text-(--color-muted)">$</span>
              {command}
            </code>
            <span className="flex items-center border-l border-(--color-rule) px-2">
              <button type="button" onClick={() => void copy()} className="key key--sm" aria-label="Copy the curl command">
                {copied ? "Copied" : "Copy"}
              </button>
            </span>
          </div>
          <p className="text-[14px] text-(--color-ink-2)">
            84.4% accuracy at 71% lower cost than always-frontier on the held-out test split.
          </p>
        </div>
      </div>
      <div className="pointer-events-none absolute right-(--gutter) bottom-6 hidden lg:block">
        <div ref={legendRef} className="cut-s flex items-center gap-6 border border-(--color-rule) bg-(--color-paper) px-4 py-2 text-[13px] text-(--color-ink-2)">
          <span className="flex items-center gap-2">
            <span className="font-mono-tabular text-(--color-accent)">{'{"…'}</span>Raw query
          </span>
          <span className="flex items-center gap-2">
            <span className="font-mono-tabular text-(--color-ink)">math_tool</span>Routed hop
          </span>
          <span className="flex items-center gap-2">
            <span className="font-mono-tabular text-(--color-error)">escalate</span>Low margin, sent back to the router
          </span>
        </div>
      </div>
    </section>
  );
}
