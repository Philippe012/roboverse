import { useEffect, useState } from "react";

import { LineChart, type Point } from "../components/LineChart";
import { fetchTelemetry, type Telemetry } from "../lib/api";
import { formatNumber } from "../lib/results";

const WINDOW_SECONDS = 120;
const POLL_MS = 1000;

interface Series {
  utilization: Point[];
  memory: Point[];
  temperature: Point[];
  power: Point[];
}

const EMPTY: Series = { utilization: [], memory: [], temperature: [], power: [] };

function append(points: Point[], t: number, value: number | null): Point[] {
  if (value === null) return points;
  return [...points.filter((p) => t - p.t <= WINDOW_SECONDS * 1000), { t, value }];
}

export function LiveGpu() {
  const [latest, setLatest] = useState<Telemetry | null>(null);
  const [series, setSeries] = useState<Series>(EMPTY);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const poll = async () => {
      try {
        const sample = await fetchTelemetry(controller.signal);
        const t = Date.now();
        setLatest(sample);
        setError(null);
        setSeries((s) => ({
          utilization: append(s.utilization, t, sample.utilization_pct),
          memory: append(s.memory, t, sample.memory_used_mib),
          temperature: append(s.temperature, t, sample.temperature_c),
          power: append(s.power, t, sample.power_w),
        }));
      } catch (e) {
        if (!controller.signal.aborted) setError((e as Error).message);
      }
    };
    void poll();
    const timer = setInterval(() => void poll(), POLL_MS);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, []);

  const charts = latest
    ? [
        { label: "GPU utilization", unit: "%", max: 100, points: series.utilization },
        { label: "VRAM used", unit: "MiB", max: latest.memory_total_mib, points: series.memory },
        { label: "Temperature", unit: "°C", max: 100, points: series.temperature },
        { label: "Power", unit: "W", max: latest.power_limit_w ?? 100, points: series.power },
      ].filter((chart) => chart.points.length > 0)
    : [];

  return (
    <div className="page">
      <div className="page-head">
        <span className="eyebrow">NVML · every second</span>
        <h1>Live GPU</h1>
      </div>

      {error && (
        <div className="notice" role="status">
          <span className="dot dot-off" />
          Gateway offline. Start the stack with{" "}
          <code>docker compose -f deploy/compose.yaml up -d</code>
        </div>
      )}

      {latest && (
        <>
          <section className="stats" aria-label="Current values">
            <Tile label="Utilization" value={formatNumber(latest.utilization_pct)} unit="%" />
            <Tile
              label="VRAM"
              value={formatNumber(latest.memory_used_mib)}
              unit={`/ ${formatNumber(latest.memory_total_mib)} MiB`}
            />
            <Tile
              label="Requests"
              value={`${latest.scheduler.active}/${latest.scheduler.max_concurrency}`}
              unit="active"
              note={`${latest.scheduler.queued} queued · ${latest.scheduler.rejected_total} rejected`}
            />
            <Tile
              label="SM clock"
              value={formatNumber(latest.sm_clock_mhz)}
              unit="MHz"
              note={`Memory ${formatNumber(latest.memory_clock_mhz)} MHz`}
            />
          </section>

          <section className="grid-2" aria-label="History">
            {charts.map((chart) => (
              <div className="card" key={chart.label}>
                <div className="card-head">
                  <span className="label">{chart.label}</span>
                  <span className="metric">
                    {formatNumber(chart.points.at(-1)?.value ?? 0)}
                    <span className="stat-unit">{chart.unit}</span>
                  </span>
                </div>
                <LineChart
                  points={chart.points}
                  max={chart.max}
                  unit={chart.unit}
                  label={chart.label}
                  windowSeconds={WINDOW_SECONDS}
                />
              </div>
            ))}
          </section>
        </>
      )}
    </div>
  );
}

function Tile({
  label,
  value,
  unit,
  note,
}: {
  label: string;
  value: string;
  unit: string;
  note?: string;
}) {
  return (
    <div className="stat">
      <span className="label">{label}</span>
      <span className="stat-value">
        {value}
        <span className="stat-unit">{unit}</span>
      </span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}
