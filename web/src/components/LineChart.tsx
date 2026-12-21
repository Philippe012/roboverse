import { useRef, useState } from "react";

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
const HEIGHT = 160;
const PAD = { top: 8, right: 8, bottom: 20, left: 36 };

export function LineChart({ points, max, unit, label, windowSeconds }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<Point | null>(null);
  const now = points.at(-1)?.t ?? 0;
  const plotW = WIDTH - PAD.left - PAD.right;
  const plotH = HEIGHT - PAD.top - PAD.bottom;
  const x = (t: number) => PAD.left + plotW * (1 - (now - t) / (windowSeconds * 1000));
  const y = (v: number) => PAD.top + plotH * (1 - Math.min(v, max) / max);
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.t)},${y(p.value)}`).join("");
  const ticks = [0, max / 2, max];

  const onMove = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box || points.length === 0) return;
    const svgX = ((event.clientX - box.left) / box.width) * WIDTH;
    const nearest = points.reduce((best, p) =>
      Math.abs(x(p.t) - svgX) < Math.abs(x(best.t) - svgX) ? p : best,
    );
    setHover(nearest);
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
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={PAD.left}
              x2={WIDTH - PAD.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--grid)"
            />
            <text
              x={PAD.left - 6}
              y={y(tick) + 4}
              textAnchor="end"
              fontSize="11"
              fill="var(--text-secondary)"
            >
              {Math.round(tick)}
            </text>
          </g>
        ))}
        <text x={PAD.left} y={HEIGHT - 4} fontSize="11" fill="var(--text-secondary)">
          -{windowSeconds}s
        </text>
        <text
          x={WIDTH - PAD.right}
          y={HEIGHT - 4}
          fontSize="11"
          textAnchor="end"
          fill="var(--text-secondary)"
        >
          now
        </text>
        <path
          d={path}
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
            stroke="var(--text-secondary)"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>
      {hover && (
        <div className="tooltip" style={{ left: `${(100 * x(hover.t)) / WIDTH}%` }}>
          {hover.value.toFixed(0)} {unit} · {Math.round((now - hover.t) / 1000)}s ago
        </div>
      )}
    </div>
  );
}
