import { useState } from "react";

export interface Bar {
  label: string;
  value: number;
  display: string;
  note: string;
  reference?: boolean;
  details: [string, string][];
}

interface Props {
  bars: Bar[];
  caption: string;
}

export function BarChart({ bars, caption }: Props) {
  const [active, setActive] = useState<string | null>(null);
  const max = Math.max(...bars.map((b) => b.value), 1e-9);

  return (
    <figure className="bars" aria-label={caption}>
      {bars.map((bar, i) => (
        <div
          key={bar.label}
          className="bar-row"
          tabIndex={0}
          onMouseEnter={() => setActive(bar.label)}
          onMouseLeave={() => setActive(null)}
          onFocus={() => setActive(bar.label)}
          onBlur={() => setActive(null)}
        >
          <span className="bar-label">{bar.label}</span>
          <div className="bar-track">
            <div
              className={bar.reference ? "bar-fill is-reference" : "bar-fill"}
              style={{ width: `${(100 * bar.value) / max}%`, animationDelay: `${i * 45}ms` }}
            />
          </div>
          <span className="bar-value">
            {bar.display}
            <small>{bar.note}</small>
          </span>
          {active === bar.label && (
            <div className="tooltip" role="tooltip">
              {bar.details.map(([key, value]) => (
                <div className="tooltip-row" key={key}>
                  <span className="muted">{key}</span>
                  <span>{value}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </figure>
  );
}
