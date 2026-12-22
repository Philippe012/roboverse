import { useEffect, useState } from "react";

export interface Telemetry {
  gpu: string;
  utilization_pct: number;
  memory_used_mib: number;
  memory_total_mib: number;
  temperature_c: number;
  power_w: number | null;
  power_limit_w: number | null;
  sm_clock_mhz: number;
  memory_clock_mhz: number;
  scheduler: {
    active: number;
    queued: number;
    max_concurrency: number;
    max_queue: number;
    rejected_total: number;
  };
}

export async function fetchTelemetry(signal?: AbortSignal): Promise<Telemetry> {
  const response = await fetch("/api/telemetry", { signal });
  if (!response.ok) throw new Error(`gateway returned ${response.status}`);
  return (await response.json()) as Telemetry;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface StreamStats {
  ttftMs: number;
  totalMs: number;
  tokens: number;
}

/** Streams a chat completion, calling onText for each piece of generated text. */
export async function streamChat(
  messages: ChatMessage[],
  onText: (text: string, kind: "reasoning" | "content") => void,
  signal: AbortSignal,
): Promise<StreamStats> {
  const start = performance.now();
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages, stream: true, stream_options: { include_usage: true } }),
    signal,
  });
  if (!response.ok || !response.body) {
    const detail = await response.text();
    throw new Error(`gateway returned ${response.status}: ${detail}`);
  }

  let firstTokenAt = 0;
  let tokens = 0;
  let usageTokens = 0;
  let buffer = "";
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop() ?? "";
    for (const event of events) {
      const data = event.replace(/^data: ?/, "").trim();
      if (!data || data === "[DONE]") continue;
      const chunk = JSON.parse(data) as {
        choices?: { delta?: { content?: string; reasoning_content?: string } }[];
        usage?: { completion_tokens?: number };
      };
      const delta = chunk.choices?.[0]?.delta;
      for (const kind of ["reasoning", "content"] as const) {
        const text = kind === "reasoning" ? delta?.reasoning_content : delta?.content;
        if (!text) continue;
        if (!firstTokenAt) firstTokenAt = performance.now();
        tokens += 1;
        onText(text, kind);
      }
      if (chunk.usage?.completion_tokens) usageTokens = chunk.usage.completion_tokens;
    }
  }
  const end = performance.now();
  return {
    ttftMs: (firstTokenAt || end) - start,
    totalMs: end - start,
    tokens: usageTokens || tokens,
  };
}

/** Whether the gateway answers its health check, polled every ten seconds. */
export function useGatewayOnline(): boolean {
  const [online, setOnline] = useState(false);
  useEffect(() => {
    const check = () =>
      fetch("/health")
        .then((r) => setOnline(r.ok))
        .catch(() => setOnline(false));
    void check();
    const timer = setInterval(() => void check(), 10_000);
    return () => clearInterval(timer);
  }, []);
  return online;
}
