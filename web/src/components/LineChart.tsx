import { useId, useRef, useState } from "react";

export interface Point {
  t: number;
  value: number;
}

interface Props {
  points: Point[];
  max: number;
  unit: string;
  label: string;
  windowSeconds: number;
}

const WIDTH = 600;
const HEIGHT = 150;
const PAD = { top: 8, right: 4, bottom: 20, left: 36 };

export function LineChart({ points, max, unit, label, windowSeconds }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const gradient = useId();
  const [hover, setHover] = useState<Point | null>(null);
  const now = points.at(-1)?.t ?? 0;
  const plotW = WIDTH - PAD.left - PAD.right;
  const plotH = HEIGHT - PAD.top - PAD.bottom;
  const x = (t: number) => PAD.left + plotW * (1 - (now - t) / (windowSeconds * 1000));
  const y = (v: number) => PAD.top + plotH * (1 - Math.min(v, max) / max);
  const line = points.map((p, i) => `${i ? "L" : "M"}${x(p.t)},${y(p.value)}`).join("");
  const first = points[0];
  const area = first ? `${line}L${x(now)},${y(0)}L${x(first.t)},${y(0)}Z` : "";

  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box || points.length === 0) return;
    const svgX = ((event.clientX - box.left) / box.width) * WIDTH;
    setHover(
      points.reduce((best, p) => (Math.abs(x(p.t) - svgX) < Math.abs(x(best.t) - svgX) ? p : best)),
    );
  };

  return (
    <div className="line-chart">
      <svg
        ref={ref}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${label}, last ${windowSeconds} seconds`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        <defs>
          <linearGradient id={gradient} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.28" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, max / 2, max].map((tick) => (
          <g key={tick}>
            <line
              x1={PAD.left}
              x2={WIDTH - PAD.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--grid)"
              vectorEffect="non-scaling-stroke"
            />
            <text
              x={PAD.left - 8}
              y={y(tick) + 4}
              textAnchor="end"
              fontSize="11"
              fill="var(--muted)"
            >
              {Math.round(tick)}
            </text>
          </g>
        ))}
        <text x={PAD.left} y={HEIGHT - 4} fontSize="11" fill="var(--muted)">
          -{windowSeconds}s
        </text>
        <text
          x={WIDTH - PAD.right}
          y={HEIGHT - 4}
          fontSize="11"
          textAnchor="end"
          fill="var(--muted)"
        >
          now
        </text>
        <path d={area} fill={`url(#${gradient})`} />
        <path
          d={line}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        {hover && (
          <line
            x1={x(hover.t)}
            x2={x(hover.t)}
            y1={PAD.top}
            y2={HEIGHT - PAD.bottom}
            stroke="var(--muted)"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      {hover && (
        <div className="line-tip" style={{ left: `${(100 * x(hover.t)) / WIDTH}%` }}>
          {hover.value.toFixed(0)} {unit} · {Math.round((now - hover.t) / 1000)}s ago
        </div>
      )}
    </div>
  );
}
