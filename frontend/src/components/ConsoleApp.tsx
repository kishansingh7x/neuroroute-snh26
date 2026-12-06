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

type ConsoleView = "console" | "telemetry" | "benchmark";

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
    <div className="flex min-h-dvh flex-col bg-[#0B0D10] text-[#E6EDF3] lg:h-dvh lg:overflow-hidden">
      {/* Top Command Bar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232A34] bg-[#111419] px-3 py-2 lg:min-h-[48px] lg:py-0">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-mono-tabular text-[13px] font-medium text-[#E6EDF3]">
            NeuroRoute // SNH-AI-02
          </span>
          <span
            className={`font-mono-tabular inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium ${
              health?.status === "ok"
                ? "border-[#232A34] text-[#94A3B8]"
                : !health && !effectiveTelemetryError
                  ? "border-[#3B4758] text-[#94A3B8]"
                  : "border-[#EF4444] text-[#EF4444]"
            }`}
          >
            {health?.status === "ok" && <span aria-hidden className="lamp mr-2" />}
            {health?.status === "ok"
              ? `online · ${health.onnx_available ? "onnx" : "semantic"} router · ${health.max_hops} hops max`
              : !health && !effectiveTelemetryError
                ? "connecting"
                : "offline"}
          </span>
        </div>

        {/* Budget Preset Segmented Control */}
        <div
          role="group"
          aria-label="Inference budget preset"
          className="flex flex-wrap items-center overflow-hidden rounded-md border border-[#232A34] bg-[#0D1014]"
        >
          {PRESET_OPTIONS.map((opt) => {
            const active = preset === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setPreset(opt.id)}
                className={`px-3 py-1 text-[12px] font-medium transition-colors duration-120 ${
                  active
                    ? "bg-[#232A34] text-[#E6EDF3]"
                    : "text-[#94A3B8] hover:bg-[#181D24] hover:text-[#E6EDF3]"
                }`}
              >
                {active && <span aria-hidden className="lamp mr-2" />}
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* View Switcher */}
        <nav aria-label="Workspace views" className="flex items-center overflow-hidden rounded-md border border-[#232A34] bg-[#0D1014]">
          <button
            type="button"
            aria-pressed={view === "console"}
            onClick={() => switchView("console")}
            className={`px-3 py-1 text-[12px] font-medium transition-colors duration-120 ${
              view === "console"
                ? "bg-[#232A34] text-[#E6EDF3]"
                : "text-[#94A3B8] hover:bg-[#181D24] hover:text-[#E6EDF3]"
            }`}
          >
            Console
          </button>
          <button
            type="button"
            aria-pressed={view === "telemetry"}
            onClick={() => switchView("telemetry")}
            className={`px-3 py-1 text-[12px] font-medium transition-colors duration-120 ${
              view === "telemetry"
                ? "bg-[#232A34] text-[#E6EDF3]"
                : "text-[#94A3B8] hover:bg-[#181D24] hover:text-[#E6EDF3]"
            }`}
          >
            Telemetry
          </button>
          <button
            type="button"
            aria-pressed={view === "benchmark"}
            onClick={() => switchView("benchmark")}
            className={`px-3 py-1 text-[12px] font-medium transition-colors duration-120 ${
              view === "benchmark"
                ? "bg-[#232A34] text-[#E6EDF3]"
                : "text-[#94A3B8] hover:bg-[#181D24] hover:text-[#E6EDF3]"
            }`}
          >
            Benchmark
          </button>
        </nav>
      </header>

      {/* Main Content */}
      {view === "benchmark" ? (
        <main className="flex min-h-0 flex-1 flex-col">
          <BenchmarkView />
        </main>
      ) : view === "telemetry" ? (
        <main className="flex min-h-0 flex-1 flex-col">
          <SystemDashboard
            health={health}
            metrics={metrics}
            healthError={effectiveTelemetryError}
            lastUpdatedAt={lastUpdatedAt}
            onRefresh={() => void fetchTelemetry()}
          />
        </main>
      ) : (
        <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[340px_minmax(0,1fr)_340px]">
          {/* Left Pane: Query & Stimulus Input */}
          <section
            aria-label="Query input and stimulus controls"
            className="flex min-w-0 flex-col gap-3 border-b border-[#232A34] bg-[#111419] p-3 lg:border-r lg:border-b-0 lg:overflow-y-auto instrument-scroll"
          >
            <form onSubmit={handleSubmit} className="flex flex-col gap-3">
              <div>
                <label
                  htmlFor="query-input"
                  className="block text-[13px] font-medium text-[#E6EDF3]"
                >
                  Query
                </label>
                <textarea
                  id="query-input"
                  rows={5}
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    if (formError) setFormError(null);
                  }}
                  placeholder="Ask a question, paste an expression like integrate(x**2, x), or attach an image or audio clip"
                  className="mt-1.5 w-full border border-[#232A34] bg-[#0D1014] p-3 text-[16px] leading-snug text-[#E6EDF3] placeholder:text-[#64748B] focus:border-[#3B4758] sm:text-[14px]"
                />
                {formError && (
                  <p role="alert" className="mt-1 text-[12px] text-[#EF4444]">
                    {formError}
                  </p>
                )}
                {promptHint && !attachment && (
                  <p className="mt-1 text-[12px] text-[#F59E0B]">{promptHint}</p>
                )}
              </div>

              {/* Sample Quick-Fill Prompts (All 4 Domains) */}
              <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
                <div className="flex items-center justify-between border-b border-[#232A34] pb-1.5">
                  <span className="text-[12px] font-medium text-[#E6EDF3]">
                    Examples
                  </span>
                  <span className="font-mono-tabular text-[11px] text-[#94A3B8]">one per route</span>
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2">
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
                      className="rounded-md border border-[#232A34] bg-[#111419] px-2 py-1.5 text-left text-[12px] text-[#E6EDF3] transition-colors duration-120 hover:border-[#3B4758] hover:bg-[#181D24]"
                    >
                      <span className="block font-medium">{sample.label}</span>
                      <span className="font-mono-tabular block text-[10px] text-[#94A3B8]">
                        {sample.domain}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Optional Media Attachment */}
              <div className="rounded-md border border-[#232A34] bg-[#0D1014] p-3">
                <label
                  htmlFor="media-file"
                  className="block text-[12px] font-medium text-[#E6EDF3]"
                >
                  Image or audio (optional)
                </label>
                <p className="mt-0.5 text-[11px] text-[#94A3B8]">
                  PNG, JPEG, WAV or MP3.
                </p>
                <input
                  ref={fileInputRef}
                  id="media-file"
                  type="file"
                  accept="image/png,image/jpeg,audio/wav,audio/mpeg"
                  onChange={handleFileChange}
                  className="mt-2 block w-full text-[12px] text-[#94A3B8] file:mr-2 file:border file:border-[#3B4758] file:bg-[#111419] file:px-3 file:py-1 file:text-[12px] file:text-[#E6EDF3]"
                />
                {attachment && (
                  <div className="font-mono-tabular mt-2 flex items-center justify-between gap-2 border border-[#232A34] bg-[#111419] px-2 py-1.5 text-[11px]">
                    <div className="min-w-0 truncate">
                      <span className="text-[#E6EDF3]">{attachment.media.mime_type}</span>
                      <span className="text-[#94A3B8]">
                        {" "}
                        · {formatBytes(attachment.sizeBytes)} · {attachment.fileName}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={clearAttachment}
                      className="shrink-0 border border-[#3B4758] px-1.5 py-0.5 text-[#E6EDF3] hover:bg-[#181D24]"
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>

              {/* Action Controls */}
              <div className="flex flex-wrap gap-2">
                {isStreaming ? (
                  <button
                    type="button"
                    onClick={handleCancel}
                    className="flex-1 rounded-md border border-[#EF4444] bg-[#0D1014] px-3 py-2 text-[13px] font-medium text-[#EF4444] transition-colors duration-120 hover:bg-[#181D24]"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="flex-1 rounded-md border border-[#E6EDF3] bg-[#E6EDF3] px-3 py-2 text-[13px] font-medium text-[#0B0D10] transition-colors duration-120 hover:bg-[#CBD5E1]"
                  >
                    Run query
                  </button>
                )}

                {errorBanner && !isStreaming && (
                  <button
                    type="button"
                    onClick={() => void executeInference()}
                    className="rounded-md border border-[#F59E0B] bg-[#0D1014] px-3 py-2 text-[13px] font-medium text-[#F59E0B] transition-colors duration-120 hover:bg-[#181D24]"
                  >
                    Retry
                  </button>
                )}
              </div>
            </form>

            {/* Backend Connection / Polling Status */}
            <div className="mt-auto border border-[#232A34] bg-[#0D1014] p-3 text-[12px]">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#E6EDF3]">Backend</span>
                <button
                  type="button"
                  onClick={() => void fetchTelemetry()}
                  className="font-mono-tabular text-[11px] text-[#94A3B8] hover:text-[#E6EDF3]"
                >
                  Refresh
                </button>
              </div>
              <div className="font-mono-tabular mt-1 text-[11px] text-[#94A3B8]">
                Providers:{" "}
                <span className="text-[#E6EDF3]">
                  {health?.providers.join(", ") || "--"}
                </span>
              </div>
              {effectiveTelemetryError && (
                <p className="font-mono-tabular mt-1 break-all text-[11px] text-[#EF4444]">
                  {effectiveTelemetryError}
                </p>
              )}
            </div>
          </section>

          {/* Center Pane: Live 6-Component DAG Execution & Response */}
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

          {/* Right Pane: Confidence Gate & OTel Telemetry Inspector */}
          <TelemetryInspector
            latestGate={latestGate}
            finalResult={finalResult}
            health={health}
            metrics={metrics}
          />
        </main>
      )}
    </div>
  );
}
