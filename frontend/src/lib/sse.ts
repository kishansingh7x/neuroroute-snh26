import { buildApiUrl } from "./config";
import type {
  ErrorEventPayload,
  GateCheckEvent,
  InferRequestPayload,
  InferResponse,
  NodeCompleteEvent,
  NodeStartEvent,
  RouteDecisionEvent,
  TokenDeltaEvent,
} from "./types";

export interface StreamHandlers {
  onRouteDecision: (ev: RouteDecisionEvent) => void;
  onNodeStart: (ev: NodeStartEvent) => void;
  onNodeComplete: (ev: NodeCompleteEvent) => void;
  onGateCheck: (ev: GateCheckEvent) => void;
  onTokenDelta: (ev: TokenDeltaEvent) => void;
  onFinalResult: (ev: InferResponse) => void;
  onSseError: (ev: ErrorEventPayload) => void;
}

function dispatchFrame(
  rawBlock: string,
  handlers: StreamHandlers,
): void {
  const lines = rawBlock.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) return;
  const payloadText = dataLines.join("\n");
  const parsed = JSON.parse(payloadText) as unknown;

  switch (eventName) {
    case "route_decision":
      handlers.onRouteDecision(parsed as RouteDecisionEvent);
      break;
    case "node_start":
      handlers.onNodeStart(parsed as NodeStartEvent);
      break;
    case "node_complete":
      handlers.onNodeComplete(parsed as NodeCompleteEvent);
      break;
    case "gate_check":
      handlers.onGateCheck(parsed as GateCheckEvent);
      break;
    case "token_delta":
      handlers.onTokenDelta(parsed as TokenDeltaEvent);
      break;
    case "final_result":
      handlers.onFinalResult(parsed as InferResponse);
      break;
    case "error":
      handlers.onSseError(parsed as ErrorEventPayload);
      break;
    default:
      break;
  }
}

export async function inferStream(
  payload: InferRequestPayload,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const url = buildApiUrl("/v1/infer");
  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let detailText = `HTTP ${response.status} ${response.statusText}`;
    try {
      const bodyText = await response.text();
      if (bodyText) {
        detailText = `${detailText}: ${bodyText}`;
      }
    } catch {
      // keep status text
    }
    throw new Error(detailText);
  }

  if (!response.body) {
    throw new Error("Response stream body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      if (frame.trim()) {
        dispatchFrame(frame, handlers);
      }
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    for (const frame of buffer.split(/\r?\n\r?\n/)) {
      if (frame.trim()) {
        dispatchFrame(frame, handlers);
      }
    }
  }
}
