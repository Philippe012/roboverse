import { Arrow } from "../components/Icons";
import { Stat } from "../components/Stat";
import { find, formatNumber, kernelResults, latestKernelFile, servingFile } from "../lib/results";

const LAYERS: [string, string[]][] = [
  ["Applications", ["Dashboard", "Agent with MCP tools", "OpenAI-compatible API"]],
  ["Engine", ["CUDA kernels", "PyTorch and Triton ops", "llama.cpp"]],
  ["Resource manager", ["VRAM-aware scheduler", "NVML telemetry", "Prometheus and Grafana"]],
  ["Infrastructure", ["RTX 3050 Ti, 4 GB", "WSL2 and Docker", "Cloud GPUs"]],
];

const CLIMB = ["naive", "tiled", "regtile_1d", "regtile_2d", "vectorized", "async"];

function bestCustom(kernel: string, size: number) {
  return kernelResults
    .filter((r) => r.kernel === kernel && r.size === size && r.check === "PASS")
    .filter((r) => !["cublas", "cutlass"].includes(r.variant))
    .sort((a, b) => b.throughput - a.throughput)[0];
}

export function Overview() {
  const fp32 = bestCustom("gemm_fp32", 4096);
  const fp16 = find("gemm_fp16", "tensor_core", 4096);
  const gemv = bestCustom("gemv_int4", 8192);
  const env = latestKernelFile?.environment;
  const passed = kernelResults.filter((r) => r.check === "PASS").length;
  const climb = CLIMB.map((variant) => find("gemm_fp32", variant, 4096)).filter(
    (r) => r !== undefined,
  );

  return (
    <div className="page">
      <section className="hero">
        <div className="streaks" aria-hidden="true">
          <i />
          <i />
          <i />
          <i />
        </div>
        <div className="hero-copy">
          <span className="eyebrow">CUDA · LLM inference · 4 GB laptop GPU</span>
          <h1>
            Kernels at the
            <br />
            <span>speed of the hardware.</span>
          </h1>
          <p className="lead">
            Hand-written GPU kernels, measured against cuBLAS and the hardware limit, serving a real
            model.
          </p>
          <div className="actions">
            <a className="button" href="#/kernels">
              Explore kernels <Arrow />
            </a>
            <a className="button button-ghost" href="#/playground">
              Try the model
            </a>
          </div>
        </div>
        {climb.length > 0 && (
          <figure className="climb" aria-label="FP32 GEMM progress at N = 4096">
            <div className="climb-head">
              <span className="label">FP32 GEMM, N = 4096</span>
              <span className="label">% of cuBLAS</span>
            </div>
            {climb.map((r, i) => (
              <div className="climb-row" key={r.variant}>
                <span className="mono">{r.variant}</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${Math.min(100, r.percent_of_cublas ?? 0)}%`,
                      animationDelay: `${150 + i * 90}ms`,
                    }}
                  />
                </div>
                <b>{formatNumber(r.percent_of_cublas ?? 0)}%</b>
              </div>
            ))}
          </figure>
        )}
      </section>

      <section className="stats" aria-label="Headline results">
        <Stat
          label="FP32 GEMM"
          value={fp32?.percent_of_cublas ?? null}
          digits={1}
          unit="% of cuBLAS"
          note={fp32 && `${formatNumber(fp32.throughput)} GFLOP/s at N=4096`}
          accent
        />
        <Stat
          label="Tensor Core GEMM"
          value={fp16 ? fp16.throughput / 1000 : null}
          digits={1}
          unit="TFLOP/s"
          note={fp16 && `${formatNumber(fp16.percent_of_cublas ?? 0, 1)}% of cuBLAS, FP16`}
        />
        <Stat
          label="INT4 GEMV"
          value={gemv?.percent_of_peak ?? null}
          digits={1}
          unit="% of peak"
          note={gemv && `${formatNumber(gemv.throughput)} GB/s memory bandwidth`}
        />
        <Stat
          label="Model decode"
          value={servingFile?.decode_tokens_per_s ?? null}
          digits={1}
          unit="tokens/s"
          note={servingFile ? "Nemotron 3 Nano 4B, Q4_K_M" : "Not measured yet"}
        />
      </section>

      <section className="card" aria-labelledby="architecture">
        <div className="card-head">
          <h2 id="architecture">Architecture</h2>
          <span className="label">Requests down, measurements up</span>
        </div>
        <div className="layers">
          {LAYERS.map(([name, items], i) => (
            <div className="layer" key={name}>
              <div className="layer-name">
                <span className="layer-index">0{i + 1}</span>
                {name}
              </div>
              <div className="layer-items">
                {items.map((item) => (
                  <span className="layer-item" key={item}>
                    {item}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {env && (
        <footer className="env">
          <span>
            <b>{passed}</b> results, all checked before timing
          </span>
          <span>
            GPU <b>{env.gpu.replace("NVIDIA GeForce ", "")}</b>
          </span>
          <span>
            Driver <b>{env.driver}</b> · CUDA <b>{env.cuda}</b>
          </span>
          <span>
            Peak <b>{formatNumber(env.peak_fp32_gflops / 1000, 1)} TFLOP/s</b> ·{" "}
            <b>{formatNumber(env.peak_bandwidth_gbs)} GB/s</b>
          </span>
          <span>
            Measured <b>{env.timestamp.slice(0, 10)}</b>
          </span>
        </footer>
      )}
    </div>
  );
}
