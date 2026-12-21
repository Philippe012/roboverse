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
      <div className="page-header">
        <h1>WebGPU</h1>
        <p>
          A tiled FP32 matrix multiply written in WGSL and run by this browser on your GPU. Each
          thread computes a 4 x 4 block from a 64 x 64 tile in workgroup memory. Results are checked
          against a double-precision product computed in JavaScript.
        </p>
      </div>

      <section className="card" aria-labelledby="webgpu-run">
        <div className="card-header">
          <h2 id="webgpu-run">Benchmark</h2>
          <button type="button" className="button" onClick={() => void run()} disabled={running}>
            {running ? "Running" : "Run benchmark"}
          </button>
        </div>
        {adapter && <p className="small muted">Adapter: {adapter}</p>}
        {error && (
          <div className="notice" role="alert">
            {error} WebGPU works in current Chrome and Edge on Windows, macOS and Android.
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
                    <td className="num">{formatNumber(r.gflops)}</td>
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
        <p className="small muted">
          Times are wall-clock per dispatch, the median of five batches of ten, so they include
          browser scheduling overhead. Matrices up to 512 are checked entry by entry; larger ones at
          512 sampled positions.
        </p>
      </section>
    </div>
  );
}
