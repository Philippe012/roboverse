import { useEffect, useRef, useState } from "react";

import { Arrow } from "../components/Icons";
import { type ChatMessage, type StreamStats, streamChat } from "../lib/api";
import { formatNumber } from "../lib/results";

interface Turn extends ChatMessage {
  reasoning?: string;
  stats?: StreamStats;
}

const SYSTEM: ChatMessage = {
  role: "system",
  content: "You are a concise assistant running on a laptop GPU.",
};

const SUGGESTIONS = [
  "Explain a CUDA warp in two sentences.",
  "Why is LLM decoding memory-bound?",
  "Write a haiku about Tensor Cores.",
];

function Meta({ stats }: { stats: StreamStats }) {
  const decodeSeconds = (stats.totalMs - stats.ttftMs) / 1000;
  const rate = decodeSeconds > 0 ? (stats.tokens - 1) / decodeSeconds : 0;
  return (
    <div className="message-meta">
      <span>
        <b>{formatNumber(rate, 1)}</b> tokens/s
      </span>
      <span>first token {formatNumber(stats.ttftMs)} ms</span>
      <span>{stats.tokens} tokens</span>
      <span>{formatNumber(stats.totalMs / 1000, 2)} s</span>
    </div>
  );
}

export function Playground() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (turns.length) end.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  const send = async (text: string) => {
    const content = text.trim();
    if (!content || busy) return;
    const history: Turn[] = [...turns, { role: "user", content }];
    setTurns([...history, { role: "assistant", content: "" }]);
    setDraft("");
    setError(null);
    setBusy(true);
    controller.current = new AbortController();

    const update = (change: (last: Turn) => Turn) =>
      setTurns((all) => [...all.slice(0, -1), change(all[all.length - 1] as Turn)]);
    try {
      const messages = [SYSTEM, ...history.map(({ role, content: c }) => ({ role, content: c }))];
      const stats = await streamChat(
        messages,
        (piece, kind) =>
          update((last) =>
            kind === "reasoning"
              ? { ...last, reasoning: (last.reasoning ?? "") + piece }
              : { ...last, content: last.content + piece },
          ),
        controller.current.signal,
      );
      update((last) => ({ ...last, stats }));
    } catch (e) {
      if (!controller.current.signal.aborted) setError((e as Error).message);
      setTurns((all) => (all.at(-1)?.content || all.at(-1)?.reasoning ? all : all.slice(0, -1)));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <span className="eyebrow">Nemotron 3 Nano 4B · streamed</span>
        <h1>Playground</h1>
      </div>

      <section className="card chat" aria-label="Conversation">
        <div className="messages" aria-live="polite">
          {turns.length === 0 ? (
            <div className="empty">
              <span className="label">Try one</span>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} type="button" className="suggestion" onClick={() => void send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            turns.map((turn, i) => {
              const streaming = busy && i === turns.length - 1;
              return (
                <div key={i} className={`message message-${turn.role}`}>
                  {turn.reasoning && (
                    <details className="reasoning" open={!turn.content}>
                      <summary>Reasoning</summary>
                      {turn.reasoning}
                    </details>
                  )}
                  {turn.content}
                  {streaming && <span className="cursor" aria-hidden="true" />}
                  {turn.stats && <Meta stats={turn.stats} />}
                </div>
              );
            })
          )}
          <div ref={end} />
        </div>
        {error && (
          <div className="notice" role="alert" style={{ margin: "0 12px 12px" }}>
            <span className="dot dot-off" /> {error}
          </div>
        )}
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            void send(draft);
          }}
        >
          <label className="visually-hidden" htmlFor="prompt">
            Message
          </label>
          <textarea
            id="prompt"
            rows={1}
            value={draft}
            placeholder="Message the model"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send(draft);
              }
            }}
          />
          {busy ? (
            <button
              type="button"
              className="button button-ghost"
              onClick={() => controller.current?.abort()}
            >
              Stop
            </button>
          ) : (
            <button type="submit" className="button" disabled={!draft.trim()} aria-label="Send">
              <Arrow />
            </button>
          )}
        </form>
      </section>
    </div>
  );
}
