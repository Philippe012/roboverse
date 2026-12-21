import { useRef, useState } from "react";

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

function describe(stats: StreamStats): string {
  const decodeSeconds = (stats.totalMs - stats.ttftMs) / 1000;
  const rate = decodeSeconds > 0 ? (stats.tokens - 1) / decodeSeconds : 0;
  return [
    `${stats.tokens} tokens`,
    `first token ${formatNumber(stats.ttftMs)} ms`,
    `${formatNumber(rate, 1)} tokens/s`,
    `total ${formatNumber(stats.totalMs / 1000, 2)} s`,
  ].join(" · ");
}

export function Playground() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const controller = useRef<AbortController | null>(null);

  const send = async () => {
    const content = draft.trim();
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
      const messages = [
        SYSTEM,
        ...history.map(({ role, content: text }) => ({ role, content: text })),
      ];
      const stats = await streamChat(
        messages,
        (text, kind) =>
          update((last) =>
            kind === "reasoning"
              ? { ...last, reasoning: (last.reasoning ?? "") + text }
              : { ...last, content: last.content + text },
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
      <div className="page-header">
        <h1>Playground</h1>
        <p>
          Chat with the served model through the gateway. Each reply shows its time to first token
          and decode speed as measured in this browser, including network and queueing time.
        </p>
      </div>

      <section className="card" aria-label="Conversation">
        <div className="chat" aria-live="polite">
          {turns.length === 0 && (
            <p className="muted small">Ask something short; replies stream token by token.</p>
          )}
          {turns.map((turn, i) => (
            <div key={i} className={`message message-${turn.role}`}>
              {turn.reasoning && (
                <details className="reasoning" open={!turn.content}>
                  <summary>Reasoning</summary>
                  {turn.reasoning}
                </details>
              )}
              {turn.content || (busy && i === turns.length - 1 && !turn.reasoning ? "..." : "")}
              {turn.stats && <div className="message-meta">{describe(turn.stats)}</div>}
            </div>
          ))}
        </div>
        {error && (
          <div className="notice" role="alert">
            {error}
          </div>
        )}
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            void send();
          }}
        >
          <label className="skip-link" htmlFor="prompt">
            Message
          </label>
          <textarea
            id="prompt"
            value={draft}
            placeholder="Message the model"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send();
              }
            }}
          />
          {busy ? (
            <button
              type="button"
              className="button button-quiet"
              onClick={() => controller.current?.abort()}
            >
              Stop
            </button>
          ) : (
            <button type="submit" className="button" disabled={!draft.trim()}>
              Send
            </button>
          )}
        </form>
      </section>
    </div>
  );
}
