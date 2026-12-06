"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  ALLOWED_MIME_TYPES,
  API_BASE_URL,
  DAG_NODES,
  POLL_INTERVAL_MS,
  PRESET_OPTIONS,
  SAMPLE_PROMPTS,
  buildApiUrl,
  normalizeDagNodeId,
} from "@/lib/config";
import { inferStream } from "@/lib/sse";
import { HeroSection } from "@/components/HeroSection";
import { SiteFooter } from "@/components/SiteFooter";
import type {
  AllowedMimeType,
  DagNodeRuntimeState,
  GateCheckEvent,
  HealthResponse,
  InferResponse,
  MediaAttachment,
  MetricsResponse,
  PresetType,
  RouteDecisionEvent,
  SseEventRecord,
} from "@/lib/types";
import { BenchmarkView } from "./BenchmarkView";
import { DagTracePanel } from "./DagTracePanel";
import { SystemDashboard } from "./SystemDashboard";
import { TelemetryInspector } from "./TelemetryInspector";

export type ConsoleView = "console" | "telemetry" | "benchmark";

interface AttachmentMeta {
  fileName: string;
  sizeBytes: number;
  media: MediaAttachment;
}

function createInitialNodes(): DagNodeRuntimeState[] {
  return DAG_NODES.map((n) => ({
    id: n.id,
    label: n.label,
    status: "idle",
    hop: null,
    provider: null,
    model: null,
    latencyMs: null,
    cragGrade: null,
    toolExitCode: null,
  }));
}

function resolveMimeType(file: File): AllowedMimeType | null {
  if ((ALLOWED_MIME_TYPES as readonly string[]).includes(file.type)) {
    return file.type as AllowedMimeType;
  }
  const lower = file.name.toLowerCase();
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
  if (lower.endsWith(".wav")) return "audio/wav";
  if (lower.endsWith(".mp3")) return "audio/mpeg";
  return null;
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === "string" ? reader.result : "";
      const commaIdx = result.indexOf(",");
      if (commaIdx === -1) {
        reject(new Error("Failed to encode file as base64."));
        return;
      }
      resolve(result.slice(commaIdx + 1));
    };
    reader.onerror = () => reject(new Error("Unable to read selected file."));
    reader.readAsDataURL(file);
  });
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ConsoleApp() {
  const [view, setView] = useState<ConsoleView>("console");
  const [preset, setPreset] = useState<PresetType>("balanced");
  const [query, setQuery] = useState<string>("");
  const [promptHint, setPromptHint] = useState<string | null>(null);
  const [attachment, setAttachment] = useState<AttachmentMeta | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [routeDecision, setRouteDecision] = useState<RouteDecisionEvent | null>(null);
  const [nodeStates, setNodeStates] = useState<DagNodeRuntimeState[]>(createInitialNodes);
  const [latestGate, setLatestGate] = useState<GateCheckEvent | null>(null);
  const [streamedAnswer, setStreamedAnswer] = useState<string>("");
  const [finalResult, setFinalResult] = useState<InferResponse | null>(null);
  const [events, setEvents] = useState<SseEventRecord[]>([]);
  const [errorBanner, setErrorBanner] = useState<{
    code: string;
    message: string;
    failoverAttempted: boolean;
  } | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const headerRef = useRef<HTMLElement | null>(null);
  const eventSeqRef = useRef<number>(0);

  // Sync view state with URL ?view=... so browser Back/Forward works
  useEffect(() => {
    const syncFromUrl = () => {
      const params = new URLSearchParams(window.location.search);
      const v = params.get("view");
      setView(v === "telemetry" || v === "benchmark" ? v : "console");
    };
    syncFromUrl();
    window.addEventListener("popstate", syncFromUrl);
    return () => window.removeEventListener("popstate", syncFromUrl);
  }, []);

  const switchView = useCallback((nextView: ConsoleView) => {
    setView(nextView);
    const url = new URL(window.location.href);
    url.searchParams.set("view", nextView);
    window.history.pushState(null, "", url.toString());
  }, []);

  const showView = useCallback(
    (nextView: ConsoleView, focusComposer = false) => {
      switchView(nextView);
      const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      requestAnimationFrame(() => {
        document.getElementById("console")?.scrollIntoView({ behavior: smooth ? "smooth" : "auto" });
        if (focusComposer && nextView === "console") {
          window.setTimeout(() => document.getElementById("query-input")?.focus({ preventScroll: true }), smooth ? 450 : 0);
        }
      });
    },
    [switchView],
  );

  const openView = useCallback((nextView: ConsoleView) => showView(nextView, true), [showView]);

  // Publish the header's real height so scroll offsets and sticky bars follow it as it reflows.
  useEffect(() => {
    const el = headerRef.current;
    if (!el) return;
    const root = document.documentElement;
    const ro = new ResizeObserver(([entry]) => {
      const h = entry.borderBoxSize?.[0]?.blockSize ?? el.getBoundingClientRect().height;
      // Floor, so a sticky bar tucks under the header by a fraction of a pixel instead of leaving a seam.
      root.style.setProperty("--header-h", `${Math.floor(h)}px`);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fetchTelemetry = useCallback(async (signal?: AbortSignal) => {
    if (!API_BASE_URL) {
      return;
    }
    try {
      const [hRes, mRes] = await Promise.all([
        fetch(buildApiUrl("/v1/health"), { signal }),
        fetch(buildApiUrl("/v1/metrics"), { signal }),
      ]);
      if (!hRes.ok) {
        throw new Error(`GET /v1/health returned HTTP ${hRes.status}`);
      }
      if (!mRes.ok) {
        throw new Error(`GET /v1/metrics returned HTTP ${mRes.status}`);
      }
      const [hJson, mJson] = (await Promise.all([hRes.json(), mRes.json()])) as [
        HealthResponse,
        MetricsResponse,
      ];
      setHealth(hJson);
      setMetrics(mJson);
      setTelemetryError(null);
      setLastUpdatedAt(new Date().toLocaleTimeString());
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setTelemetryError(
        `${(err as Error).message} (endpoint: ${API_BASE_URL || "unconfigured"})`,
      );
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const kickoff = window.setTimeout(() => {
      void fetchTelemetry(controller.signal);
    }, 0);
    const timer = window.setInterval(() => {
      void fetchTelemetry(controller.signal);
    }, POLL_INTERVAL_MS);
    return () => {
      controller.abort();
      window.clearTimeout(kickoff);
      window.clearInterval(timer);
    };
  }, [fetchTelemetry]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setFormError(null);
    const file = e.target.files?.[0];
    if (!file) return;
    const mime = resolveMimeType(file);
    if (!mime) {
      setFormError(
        `Unsupported media type "${file.type || file.name}". Allowed: image/png, image/jpeg, audio/wav, audio/mpeg.`,
      );
      e.target.value = "";
      return;
    }
    try {
      const dataBase64 = await readFileAsBase64(file);
      setAttachment({
        fileName: file.name,
        sizeBytes: file.size,
        media: { mime_type: mime, data_base64: dataBase64 },
      });
    } catch (err) {
      setFormError((err as Error).message);
    }
  };

  const clearAttachment = () => {
    setAttachment(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const executeInference = useCallback(async () => {
    const trimmed = query.trim();
    if (!trimmed) {
      setFormError("Enter a non-empty query or choose a sample domain prompt.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const t0 = performance.now();
    eventSeqRef.current = 0;

    setFormError(null);
    setErrorBanner(null);
    setIsStreaming(true);

    // Bring the answer into view when it starts below the fold (always on phones, rarely on desktop).
    requestAnimationFrame(() => {
      const panel = document.getElementById("answer-panel");
      if (panel && panel.getBoundingClientRect().top > window.innerHeight * 0.6) {
        const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        panel.scrollIntoView({ block: "start", behavior: smooth ? "smooth" : "auto" });
      }
    });
    setRouteDecision(null);
    setNodeStates(createInitialNodes());
    setLatestGate(null);
    setStreamedAnswer("");
    setFinalResult(null);
    setEvents([]);

    const pushEvent = (record: Omit<SseEventRecord, "id" | "timestampMs">) => {
      eventSeqRef.current += 1;
      const next = {
        ...record,
        id: eventSeqRef.current,
        timestampMs: performance.now() - t0,
      } as SseEventRecord;
      setEvents((prev) => [...prev, next]);
    };

    try {
      await inferStream(
        {
          query: trimmed,
          preset,
          media: attachment?.media ?? null,
          stream: true,
        },
        {
          onRouteDecision: (ev) => {
            setRouteDecision(ev);
            pushEvent({ type: "route_decision", data: ev });
          },
          onNodeStart: (ev) => {
            const normId = normalizeDagNodeId(ev.node_id);
            setNodeStates((prev) => {
              const exists = prev.some((n) => n.id === normId);
              const updated = prev.map((n) =>
                n.id === normId
                  ? {
                      ...n,
                      status: "running" as const,
                      hop: ev.hop,
                      provider: ev.provider,
                      model: ev.model,
                    }
                  : n,
              );
              return exists
                ? updated
                : [
                    ...updated,
                    {
                      id: normId,
                      label: ev.node_id,
                      status: "running",
                      hop: ev.hop,
                      provider: ev.provider,
                      model: ev.model,
                      latencyMs: null,
                      cragGrade: null,
                      toolExitCode: null,
                    },
                  ];
            });
            pushEvent({ type: "node_start", data: ev });
          },
          onNodeComplete: (ev) => {
            const normId = normalizeDagNodeId(ev.node_id);
            setNodeStates((prev) =>
              prev.map((n) =>
                n.id === normId
                  ? {
                      ...n,
                      status: ev.status,
                      hop: ev.hop,
                      latencyMs: ev.latency_ms,
                      cragGrade: ev.crag_grade ?? n.cragGrade,
                      toolExitCode:
                        ev.tool_exit_code !== undefined ? ev.tool_exit_code : n.toolExitCode,
                    }
                  : n,
              ),
            );
            pushEvent({ type: "node_complete", data: ev });
          },
          onGateCheck: (ev) => {
            setLatestGate(ev);
            pushEvent({ type: "gate_check", data: ev });
          },
          onTokenDelta: (ev) => {
            setStreamedAnswer((prev) => prev + ev.delta);
            pushEvent({ type: "token_delta", data: ev });
          },
          onFinalResult: (ev) => {
            setFinalResult(ev);
            pushEvent({ type: "final_result", data: ev });
          },
          onSseError: (ev) => {
            setErrorBanner({
              code: ev.code,
              message: ev.message,
              failoverAttempted: ev.failover_attempted,
            });
            pushEvent({ type: "error", data: ev });
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorBanner({
          code: "STREAM_ERROR",
          message: `${(err as Error).message} (target: ${API_BASE_URL || "NEXT_PUBLIC_API_BASE_URL unset"})`,
          failoverAttempted: false,
        });
      }
    } finally {
      setIsStreaming(false);
      void fetchTelemetry();
    }
  }, [attachment, fetchTelemetry, preset, query]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void executeInference();
  };

  const handleCancel = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  const effectiveTelemetryError = !API_BASE_URL
    ? "NEXT_PUBLIC_API_BASE_URL is unset. Copy frontend/.env.example to frontend/.env.local."
    : telemetryError;

  return (
    <div id="top" className="flex min-h-dvh flex-col bg-(--color-paper-2) text-(--color-ink)">
      <header
        ref={headerRef}
        className="sticky top-0 z-(--z-sticky-nav) border-b border-(--color-rule) bg-(--color-paper) pt-[env(safe-area-inset-top)]"
      >
        <div className="site-header shell flex flex-wrap items-center gap-x-[clamp(12px,2.5vw,24px)] gap-y-2 py-2">
          <a href="#top" className="brand wordmark shrink-0" aria-label="NeuroRoute, back to the top">
            NeuroRoute
          </a>
          <span role="status" className="header-status flex flex-wrap items-baseline gap-x-[clamp(8px,1.5vw,12px)] gap-y-0.5 text-[clamp(12px,0.7rem+0.3vw,13px)]">
            <span
              className={
                health?.status === "ok"
                  ? "font-medium text-(--color-success)"
                  : !health && !effectiveTelemetryError
                    ? "text-(--color-muted)"
                    : "font-medium text-(--color-error)"
              }
            >
              {health?.status === "ok"
                ? "Online"
                : !health && !effectiveTelemetryError
                  ? "Connecting"
                  : "Offline"}
            </span>
            {health?.status === "ok" && (
              <>
                <span className="text-(--color-ink-2)">{health.onnx_available ? "ONNX" : "Semantic"} router</span>
                <span className="text-(--color-ink-2)">max {health.max_hops} hops</span>
              </>
            )}
          </span>

          <nav aria-label="Workspace views" className="tray header-tray">
            <button type="button" aria-pressed={view === "console"} onClick={() => showView("console")}>
              Console
            </button>
            <button type="button" aria-pressed={view === "telemetry"} onClick={() => showView("telemetry")}>
              Telemetry
            </button>
            <button type="button" aria-pressed={view === "benchmark"} onClick={() => showView("benchmark")}>
              Benchmark
            </button>
          </nav>
        </div>
      </header>

      <HeroSection onOpenConsole={() => openView("console")} onOpenBenchmark={() => openView("benchmark")} />

      <div id="console" className="flex flex-col">
        {view === "benchmark" ? (
          <main className="flex flex-col">
            <BenchmarkView />
          </main>
        ) : view === "telemetry" ? (
          <main className="flex flex-col">
            <SystemDashboard
              health={health}
              metrics={metrics}
              healthError={effectiveTelemetryError}
              lastUpdatedAt={lastUpdatedAt}
              onRefresh={() => void fetchTelemetry()}
            />
          </main>
        ) : (
          <main className="flex flex-col">
            {/* Composer: one question in, the trace below */}
            <section aria-labelledby="composer-title" className="shell flex justify-center pt-[clamp(24px,min(1.5rem+3vw,6svh),72px)] pb-[clamp(16px,min(1rem+2vw,4svh),40px)]">
              <div className="flex w-full max-w-[760px] flex-col gap-(--space-lg)">
                <div className="flex flex-col items-center gap-2 text-center">
                  <h2 id="composer-title" className="view-title">
                    What should NeuroRoute answer?
                  </h2>
                  <p className="max-w-[54ch] text-[15px] text-(--color-ink-2)">
                    The router sends it to the cheapest model that can answer, and the trace below shows every hop
                  </p>
                </div>

                <form onSubmit={handleSubmit} className="composer flex flex-col gap-1 p-1">
                  {attachment && (
                    <div className="flex flex-wrap gap-2 px-1 pt-1">
                      <span className="file-chip font-mono-tabular">
                        <span className="min-w-0 truncate">{attachment.fileName}</span>
                        <span className="shrink-0 text-(--color-muted)">{formatBytes(attachment.sizeBytes)}</span>
                        <button
                          type="button"
                          onClick={clearAttachment}
                          aria-label={`Remove ${attachment.fileName}`}
                          className="key key--sm !min-h-6 !min-w-6 !px-0"
                        >
                          <svg aria-hidden width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
                            <path d="M3 3l6 6M9 3l-6 6" />
                          </svg>
                        </button>
                      </span>
                    </div>
                  )}

                  <div className="composer-field flex flex-col">
                    <label htmlFor="query-input" className="visually-hidden">
                      Query
                    </label>
                    <textarea
                      id="query-input"
                      onKeyDown={(e) => {
                        // Enter runs the query; Shift+Enter adds a new line.
                        if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                          e.preventDefault();
                          if (!isStreaming) e.currentTarget.form?.requestSubmit();
                        }
                      }}
                      rows={3}
                      value={query}
                      onChange={(e) => {
                        setQuery(e.target.value);
                        if (formError) setFormError(null);
                      }}
                      placeholder="Ask anything, or paste an expression like integrate(x**2, x)"
                      className="w-full bg-transparent px-4 pt-3.5 pb-1 text-(--color-ink) placeholder:text-(--color-muted) focus:outline-none"
                    />
                    <div className="flex items-center gap-2 p-2 pl-3">
                      <span className="select-key">
                        <label htmlFor="preset-select" className="visually-hidden">
                          Budget preset
                        </label>
                        <select
                          id="preset-select"
                          value={preset}
                          onChange={(e) => setPreset(e.target.value as PresetType)}
                        >
                          {PRESET_OPTIONS.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                        <svg aria-hidden width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M3 4.5l3 3 3-3" />
                        </svg>
                      </span>
                      <label className="key key--sm attach-key shrink-0" title="Attach an image or audio clip: PNG, JPEG, WAV or MP3">
                        <svg aria-hidden width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M13.5 7.5l-5.6 5.6a3.5 3.5 0 0 1-5-5l6-6a2.3 2.3 0 0 1 3.3 3.3l-6 6a1.2 1.2 0 0 1-1.7-1.7l5.5-5.5" />
                        </svg>
                        <span className="attach-text">Attach</span>
                        <input
                          ref={fileInputRef}
                          id="media-file"
                          type="file"
                          aria-label="Attach an image or audio clip (PNG, JPEG, WAV or MP3)"
                          accept="image/png,image/jpeg,audio/wav,audio/mpeg"
                          onChange={handleFileChange}
                          className="visually-hidden"
                        />
                      </label>
                      <span className="ml-auto flex shrink-0 items-center gap-2">
                      {errorBanner && !isStreaming && (
                        <button type="button" onClick={() => void executeInference()} className="key key--sm">
                          Retry
                        </button>
                      )}
                      {isStreaming ? (
                        <button type="button" onClick={handleCancel} className="key key--danger">
                          Stop
                        </button>
                      ) : (
                        <button type="submit" className="key key--primary">
                          Run
                          <svg aria-hidden width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M8 13V3M3.5 7.5L8 3l4.5 4.5" />
                          </svg>
                        </button>
                      )}
                      </span>
                    </div>
                  </div>
                </form>

                {(formError || (promptHint && !attachment)) && (
                  <div className="-mt-2 flex flex-col gap-1 px-1 text-[13px]">
                    {formError && (
                      <p role="alert" className="text-(--color-error)">
                        {formError}
                      </p>
                    )}
                    {promptHint && !attachment && <p className="text-(--color-accent)">{promptHint}</p>}
                  </div>
                )}

                <div role="group" aria-label="Example queries, one per route" className="flex flex-wrap justify-center gap-2">
                  {SAMPLE_PROMPTS.map((sample) => (
                    <button
                      key={sample.domain}
                      type="button"
                      onClick={() => {
                        setQuery(sample.query);
                        setPreset(sample.preset);
                        setPromptHint(sample.requiresMediaHint ?? null);
                        setFormError(null);
                      }}
                      className="key key--sm"
                    >
                      {sample.label}
                    </button>
                  ))}
                </div>
              </div>
            </section>

            {/* Trace: route, nodes and answer, with the gate and backend beside it when there is room */}
            <section aria-label="Route trace" className="border-t border-(--color-rule) bg-(--color-paper)">
              <div className="shell @container py-(--gap-fluid)">
                <div className="grid grid-cols-1 gap-(--gap-fluid) @4xl:grid-cols-[minmax(0,1fr)_minmax(280px,340px)]">
                  <DagTracePanel
                    isStreaming={isStreaming}
                    routeDecision={routeDecision}
                    nodeStates={nodeStates}
                    latestGate={latestGate}
                    streamedAnswer={streamedAnswer}
                    finalResult={finalResult}
                    events={events}
                    errorBanner={errorBanner}
                  />
                  <div className="flex min-w-0 flex-col gap-3">
                    <TelemetryInspector
                      latestGate={latestGate}
                      finalResult={finalResult}
                      health={health}
                      metrics={metrics}
                    />
                    <div className="cut border border-(--color-rule) bg-(--color-paper-2) p-3 text-[12px]">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[14px] font-medium text-(--color-ink)">Backend</span>
                        <button type="button" onClick={() => void fetchTelemetry()} className="key key--sm">
                          Refresh
                        </button>
                      </div>
                      <div className="font-mono-tabular mt-2 text-[12px] text-(--color-ink-2)">
                        Providers: <span className="text-(--color-ink)">{health?.providers.join(", ") || "--"}</span>
                      </div>
                      {effectiveTelemetryError && (
                        <p className="font-mono-tabular mt-1 break-all text-[12px] text-(--color-error)">
                          {effectiveTelemetryError}
                        </p>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </main>
        )}
      </div>

      <SiteFooter onOpenView={openView} />
    </div>
  );
}
