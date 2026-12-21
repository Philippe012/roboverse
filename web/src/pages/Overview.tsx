import { Stat } from "../components/Stat";
import { find, formatNumber, kernelResults, latestKernelFile, servingFile } from "../lib/results";

const LAYERS = [
  {
    name: "Applications",
    note: "what users touch",
    items: [
      ["Web dashboard", "web/"],
      ["Agent and MCP tools", "agent/"],
      ["OpenAI-compatible clients", "/v1/chat/completions"],
    ],
  },
  {
    name: "Roboverse engine",
    note: "kernels and serving",
    items: [
      ["CUDA kernels", "kernels/"],
      ["PyTorch and Triton ops", "python/roboverse/"],
      ["llama.cpp server", "serving/"],
    ],
  },
  {
    name: "Resource manager",
    note: "admission and limits",
    items: [
      ["VRAM-aware scheduler", "serving/gateway/"],
      ["GPU telemetry", "NVML exporter"],
      ["Metrics", "Prometheus, Grafana"],
    ],
  },
  {
    name: "Infrastructure",
    note: "where it runs",
    items: [
      ["RTX 3050 Ti Laptop", "sm_86, 4 GB"],
      ["WSL2 and Docker", "deploy/"],
      ["Rented GPUs", "cloud/, distributed/"],
    ],
  },
];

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
  const passed = kernelResults.filter((r) => r.check === "PASS").length;
  const env = latestKernelFile?.environment;

  return (
    <div className="page">
      <div className="page-header">
        <h1>Roboverse</h1>
        <p>
          GPU kernels for LLM inference, written in CUDA, measured against cuBLAS and the hardware
          limits of a 4 GB laptop GPU, and used to serve a real model behind an OpenAI-compatible
          gateway.
        </p>
      </div>

      <section className="grid" aria-label="Headline results">
        {fp32 && (
          <Stat
            label="FP32 GEMM, N=4096"
            value={formatNumber(fp32.percent_of_cublas ?? 0, 1)}
            unit="% of cuBLAS"
            note={`${fp32.variant}: ${formatNumber(fp32.throughput)} GFLOP/s`}
          />
        )}
        {fp16 && (
          <Stat
            label="FP16 Tensor Core GEMM"
            value={formatNumber(fp16.throughput / 1000, 1)}
            unit="TFLOP/s"
            note={`${formatNumber(fp16.percent_of_cublas ?? 0, 1)}% of cublasGemmEx`}
          />
        )}
        {gemv && (
          <Stat
            label="INT4 GEMV, 8192 x 8192"
            value={formatNumber(gemv.percent_of_peak, 1)}
            unit="% of DRAM peak"
            note={`${formatNumber(gemv.throughput)} GB/s, ${gemv.variant}`}
          />
        )}
        <Stat
          label="Model decode speed"
          value={servingFile ? formatNumber(servingFile.decode_tokens_per_s, 1) : "Not measured"}
          unit={servingFile ? "tokens/s" : undefined}
          note={servingFile?.model ?? "Run the serving benchmark to fill this in"}
        />
      </section>

      <section className="card" aria-labelledby="architecture">
        <div className="card-header">
          <h2 id="architecture">Architecture</h2>
          <p>Requests flow down; measurements flow back up.</p>
        </div>
        <div className="layers">
          {LAYERS.map((layer, i) => (
            <div key={layer.name}>
              {i > 0 && (
                <div className="layer-arrow" aria-hidden="true">
                  &#8595;
                </div>
              )}
              <div className="layer">
                <div className="layer-name">
                  {layer.name}
                  <span>{layer.note}</span>
                </div>
                <div className="layer-items">
                  {layer.items.map(([title, where]) => (
                    <div className="layer-item" key={title}>
                      {title}
                      <code>{where}</code>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {env && (
        <section className="card" aria-labelledby="method">
          <h2 id="method">How the numbers are produced</h2>
          <p className="muted small">
            Every figure on this site is read from a JSON file in <code>results/</code>, written by
            the benchmark runner on the machine below. {passed} measured kernel results are loaded,
            and each passed a correctness check against cuBLAS, PyTorch or a double-precision CPU
            reference before it was timed.
          </p>
          <div className="table-wrap">
            <table>
              <tbody>
                <tr>
                  <th scope="row">GPU</th>
                  <td>{env.gpu}</td>
                </tr>
                <tr>
                  <th scope="row">Driver, CUDA</th>
                  <td>
                    {env.driver}, {env.cuda}
                  </td>
                </tr>
                <tr>
                  <th scope="row">Peak FP32 / FP16 Tensor</th>
                  <td>
                    {formatNumber(env.peak_fp32_gflops)} /{" "}
                    {formatNumber(env.peak_fp16_tensor_gflops)} GFLOP/s
                  </td>
                </tr>
                <tr>
                  <th scope="row">Peak bandwidth</th>
                  <td>{formatNumber(env.peak_bandwidth_gbs)} GB/s</td>
                </tr>
                <tr>
                  <th scope="row">Latest run</th>
                  <td>
                    {env.timestamp.slice(0, 10)}, commit <code>{env.git_commit}</code>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
