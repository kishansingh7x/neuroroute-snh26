export type PresetType = "edge_low_latency" | "balanced" | "high_assurance";

export type AllowedMimeType = "image/png" | "image/jpeg" | "audio/wav" | "audio/mpeg";

export type RouterSource = "onnx" | "semantic" | "guard";

export type CragGrade = "Correct" | "Incorrect" | "Ambiguous";

export interface MediaAttachment {
  mime_type: AllowedMimeType;
  data_base64: string;
}

export interface InferRequestPayload {
  query: string;
  preset: PresetType;
  media: MediaAttachment | null;
  stream: boolean;
  session_id?: string;
}

export interface ConfidenceGateResult {
  passed: boolean;
  tool_exit_code: number | null;
  schema_valid: boolean;
  crag_grade: CragGrade | null;
  router_margin: number;
}

export interface TelemetryResult {
  gen_ai_request_model: string;
  provider: string;
  pre_router_ms: number;
  total_latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
}

export interface InferResponse {
  trace_id: string;
  answer: string;
  preset: PresetType;
  cache_hit: boolean;
  hops_used: number;
  execution_path: string[];
  provider_failover: boolean;
  confidence_gate: ConfidenceGateResult;
  telemetry: TelemetryResult;
}

export interface RouteDecisionEvent {
  trace_id: string;
  pre_router_ms: number;
  router_source: RouterSource;
  complexity_score: number;
  bandit_arm: string;
  preset: PresetType;
  domain?: string | null;
  confidence?: number | null;
  margin?: number | null;
}

export interface NodeStartEvent {
  trace_id: string;
  hop: number;
  node_id: string;
  provider: string;
  model: string;
}

export interface NodeCompleteEvent {
  trace_id: string;
  hop: number;
  node_id: string;
  latency_ms: number;
  status: "ok" | "failed" | "skipped";
  crag_grade?: CragGrade | null;
  tool_exit_code?: number | null;
}

export interface GateSignals {
  schema_valid: boolean;
  tool_ok: boolean;
  crag_grade: CragGrade | null;
  margin: number;
}

export interface GateCheckEvent {
  trace_id: string;
  hop: number;
  passed: boolean;
  signals: GateSignals;
  escalate_to: string | null;
}

export interface TokenDeltaEvent {
  trace_id: string;
  delta: string;
}

export interface ErrorEventPayload {
  trace_id: string;
  code: string;
  message: string;
  failover_attempted: boolean;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  max_hops: number;
  onnx_available: boolean;
  providers: string[];
  qdrant_collection: string;
}

export interface BanditArmStats {
  arm: string;
  pulls: number;
  total_reward?: number;
  avg_score: number;
  total_cost_usd: number;
  weights?: number[];
}

export interface OtelSpanRow {
  span_id: string;
  trace_id: string;
  parent_span_id: string | null;
  name: string;
  start_time_ns: number;
  end_time_ns: number;
  status_code: string;
  gen_ai_request_model: string | null;
  gen_ai_system: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  latency_ms: number | null;
  cost_usd: number | null;
  attributes_json: string;
  created_at: number;
}

export interface MetricsResponse {
  total_requests: number;
  cache_hits: number;
  failovers: number;
  avg_latency_ms: number;
  avg_pre_router_ms?: number;
  total_cost_usd: number;
  frontier_baseline_cost_usd?: number;
  frontier_baseline_model?: string;
  cost_savings_usd?: number;
  cost_savings_pct?: number;
  total_input_tokens: number;
  total_output_tokens: number;
  providers?: string[];
  provider_breakdown?: Record<string, { requests: number; cost_usd: number; failovers: number }>;
  domain_distribution?: Record<string, number>;
  bandit_arms: BanditArmStats[];
  recent_spans: OtelSpanRow[];
}

export type SseEventRecord =
  | { id: number; type: "route_decision"; timestampMs: number; data: RouteDecisionEvent }
  | { id: number; type: "node_start"; timestampMs: number; data: NodeStartEvent }
  | { id: number; type: "node_complete"; timestampMs: number; data: NodeCompleteEvent }
  | { id: number; type: "gate_check"; timestampMs: number; data: GateCheckEvent }
  | { id: number; type: "token_delta"; timestampMs: number; data: TokenDeltaEvent }
  | { id: number; type: "final_result"; timestampMs: number; data: InferResponse }
  | { id: number; type: "error"; timestampMs: number; data: ErrorEventPayload };

export type DagNodeStatus = "idle" | "running" | "ok" | "failed" | "skipped";

export interface DagNodeRuntimeState {
  id: string;
  label: string;
  status: DagNodeStatus;
  hop: number | null;
  provider: string | null;
  model: string | null;
  latencyMs: number | null;
  cragGrade: CragGrade | null;
  toolExitCode: number | null;
}
