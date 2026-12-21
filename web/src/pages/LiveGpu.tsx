import { useEffect, useState } from "react";

import { LineChart, type Point } from "../components/LineChart";
import { Stat } from "../components/Stat";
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
      <div className="page-header">
        <h1>Live GPU</h1>
        <p>
          Telemetry read through NVML by the gateway once per second, with the scheduler state that
          decides whether a new request is admitted.
        </p>
      </div>

      {error && (
        <div className="notice" role="status">
          The gateway is not reachable ({error}). Start it with{" "}
          <code>docker compose -f deploy/compose.yaml up</code> or{" "}
          <code>python -m serving.gateway</code>.
        </div>
      )}

      {latest && (
        <>
          <section className="grid" aria-label="Current values">
            <Stat label="Utilization" value={formatNumber(latest.utilization_pct)} unit="%" />
            <Stat
              label="VRAM"
              value={formatNumber(latest.memory_used_mib)}
              unit={`/ ${formatNumber(latest.memory_total_mib)} MiB`}
            />
            <Stat
              label="Requests"
              value={`${latest.scheduler.active} / ${latest.scheduler.max_concurrency}`}
              unit="active"
              note={`${latest.scheduler.queued} queued, ${latest.scheduler.rejected_total} rejected since start`}
            />
            <Stat
              label="Clocks"
              value={formatNumber(latest.sm_clock_mhz)}
              unit="MHz"
              note={`Memory ${formatNumber(latest.memory_clock_mhz)} MHz`}
            />
          </section>

          <section className="grid-wide" aria-label="History">
            {charts.map((chart) => (
              <div className="card" key={chart.label}>
                <div className="card-header">
                  <h2>{chart.label}</h2>
                  <p>
                    {formatNumber(chart.points.at(-1)?.value ?? 0)} {chart.unit}
                  </p>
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
