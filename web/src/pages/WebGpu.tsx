import { useState } from "react";

import { CheckBadge } from "../components/Stat";
import { formatNumber } from "../lib/results";
import { type GemmRun, requestDevice, runGemm } from "../webgpu/gemm";

const SIZES = [256, 512, 1024, 2048];

export function WebGpu() {
  const [adapter, setAdapter] = useState<string | null>(null);
  const [runs, setRuns] = useState<GemmRun[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const run = async () => {
    setRunning(true);
    setError(null);
    setRuns([]);
    try {
      const { device, adapter: name } = await requestDevice();
      setAdapter(name || "unnamed adapter");
      for (const n of SIZES) {
        const result = await runGemm(device, n);
        setRuns((all) => [...all, result]);
      }
      device.destroy();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <span className="eyebrow">WGSL · runs on your GPU</span>
        <h1>WebGPU</h1>
        <p className="lead">
          A tiled FP32 matrix multiply in your browser, checked against a float64 CPU result.
        </p>
      </div>

      <section className="card" aria-labelledby="webgpu-run">
        <div className="card-head">
          <div>
            <h2 id="webgpu-run">Benchmark</h2>
            <p className="muted small">{adapter ? `Adapter: ${adapter}` : "N = 256 to 2048"}</p>
          </div>
          <button type="button" className="button" onClick={() => void run()} disabled={running}>
            {running ? "Running…" : "Run benchmark"}
          </button>
        </div>
        {error && (
          <div className="notice" role="alert">
            <span className="dot dot-off" /> {error} Use a current Chrome or Edge.
          </div>
        )}
        {runs.length > 0 && (
          <div className="table-wrap" aria-live="polite">
            <table>
              <thead>
                <tr>
                  <th className="num">N</th>
                  <th className="num">Time (ms)</th>
                  <th className="num">GFLOP/s</th>
                  <th className="num">Max error</th>
                  <th>Check</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.n}>
                    <td className="num">{r.n}</td>
                    <td className="num">{formatNumber(r.medianMs, 3)}</td>
                    <td className="num">
                      <b>{formatNumber(r.gflops)}</b>
                    </td>
                    <td className="num">{r.maxError.toExponential(2)}</td>
                    <td>
                      <CheckBadge check={r.passed ? "PASS" : "FAIL"} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
