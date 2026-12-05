import type { AllowedMimeType, PresetType } from "./types";

const rawBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "";

export const API_BASE_URL = rawBaseUrl.trim().replace(/\/+$/, "");

export function buildApiUrl(path: string): string {
  if (!API_BASE_URL) {
    throw new Error(
      "NEXT_PUBLIC_API_BASE_URL is not configured. Copy frontend/.env.example to frontend/.env.local.",
    );
  }
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalizedPath}`;
}

export const ALLOWED_MIME_TYPES: readonly AllowedMimeType[] = [
  "image/png",
  "image/jpeg",
  "audio/wav",
  "audio/mpeg",
];

export const PRESET_OPTIONS: ReadonlyArray<{
  id: PresetType;
  label: string;
  hint: string;
}> = [
  // Hints describe behaviour only; latency targets live in backend/config.json and are not enforced.
  { id: "edge_low_latency", label: "Edge / Low-Latency", hint: "Smallest tier first, no verifier" },
  { id: "balanced", label: "Balanced", hint: "Router-picked tier, escalates on gate failure" },
  { id: "high_assurance", label: "High-Assurance", hint: "Larger tiers + cross-model verifier" },
];

export interface SamplePrompt {
  domain: "factual_qa" | "multi_hop_rag" | "math_symbolic" | "multimodal_high_risk";
  label: string;
  preset: PresetType;
  query: string;
  requiresMediaHint?: string;
}

// Grounded sample queries aligned with eval/calibration.jsonl (never eval/test.jsonl)
export const SAMPLE_PROMPTS: readonly SamplePrompt[] = [
  {
    domain: "factual_qa",
    label: "Factual QA",
    preset: "edge_low_latency",
    query: "Which data structure operates in First-In, First-Out (FIFO) order?",
  },
  {
    domain: "multi_hop_rag",
    label: "Multi-Hop RAG",
    preset: "balanced",
    query: "How do Lumora-7 waveguide FOV and BLE packet limits constrain wearable audio streaming?",
  },
  {
    domain: "math_symbolic",
    label: "Math / SymPy",
    preset: "edge_low_latency",
    query: "Evaluate the definite integral of 3*x**2 from x=0 to x=4",
  },
  {
    domain: "multimodal_high_risk",
    label: "Multimodal / High-Risk",
    preset: "high_assurance",
    query: "Read the handwritten pharmacy dosage label in the attached JPEG and flag any illegible digits.",
    requiresMediaHint: "Attach an image (PNG/JPEG) or audio (WAV/MP3) file for full multimodal execution.",
  },
];

export const DAG_NODES: ReadonlyArray<{ id: string; label: string; group: string }> = [
  { id: "math_tool", label: "SymPy AST Sandbox", group: "Tool / Retrieval" },
  { id: "crag_rag", label: "Qdrant + CRAG Grader", group: "Tool / Retrieval" },
  { id: "multimodal_vision", label: "Multimodal Vision", group: "Multimodal" },
  { id: "multimodal_audio", label: "Multimodal Audio", group: "Multimodal" },
  { id: "tier_1_small", label: "Tier 1 Small", group: "LLM Tiers" },
  { id: "tier_2_mid", label: "Tier 2 Medium", group: "LLM Tiers" },
  { id: "tier_3_frontier", label: "Tier 3 Reasoning", group: "LLM Tiers" },
  { id: "verifier", label: "Cross-Model Verifier", group: "Assurance" },
];

const NODE_ID_ALIASES: Record<string, string> = {
  sympy_tool: "math_tool",
  math_tool: "math_tool",
  crag_rag: "crag_rag",
  multimodal_vision: "multimodal_vision",
  multimodal_audio: "multimodal_audio",
  tier_1_small: "tier_1_small",
  tier_2_mid: "tier_2_mid",
  tier_2_medium: "tier_2_mid",
  tier_3_frontier: "tier_3_frontier",
  tier_3_reasoning: "tier_3_frontier",
  verifier: "verifier",
};

export function normalizeDagNodeId(rawNodeId: string): string {
  return NODE_ID_ALIASES[rawNodeId] ?? rawNodeId;
}

export const BANDIT_FEATURE_LABELS = [
  "bias",
  "complexity",
  "confidence",
  "margin",
  "lambda",
  "rag_or_risk",
] as const;

export const POLL_INTERVAL_MS = 5000;
