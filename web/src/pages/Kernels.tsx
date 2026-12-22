import { useState } from "react";

import { type Bar, BarChart } from "../components/BarChart";
import { Segmented } from "../components/Segmented";
import { CheckBadge } from "../components/Stat";
import { formatNumber, type KernelResult, kernelResults, tritonFile } from "../lib/results";

type KernelInfo = [key: string, title: string, description: string];

const FP32: KernelInfo = ["gemm_fp32", "FP32 GEMM", "N × N matrix multiply"];
const KERNELS: KernelInfo[] = [
  FP32,
  ["gemm_fp16", "FP16 GEMM", "Tensor Cores, FP32 accumulate"],
  ["gemv_int4", "INT4 GEMV", "Quantized matrix-vector, N × N weights"],
  ["softmax", "Softmax", "2²⁴ elements, rows of N"],
  ["rmsnorm", "RMSNorm", "2²⁴ elements, rows of N"],
  ["attention", "Attention", "Causal, head dimension 64, sequence N"],
];

const REFERENCES = new Set(["cublas", "cutlass", "torch", "llama_cpp_q4_0"]);

type View = "Chart" | "Table";
const VIEWS: View[] = ["Chart", "Table"];

function toBar(r: KernelResult): Bar {
  const peak = `${formatNumber(r.percent_of_peak, 1)}% of peak`;
  return {
    label: r.variant,
    value: r.throughput,
    display: `${formatNumber(r.throughput)} ${r.unit}`,
    note:
      r.percent_of_cublas === null ? peak : `${formatNumber(r.percent_of_cublas, 1)}% of cuBLAS`,
    reference: REFERENCES.has(r.variant),
    details: [
      ["Time", `${formatNumber(r.ms, 3)} ms`],
      ["Of peak", `${formatNumber(r.percent_of_peak, 1)}%`],
      [
        "Of cuBLAS",
        r.percent_of_cublas === null ? "—" : `${formatNumber(r.percent_of_cublas, 1)}%`,
      ],
      ["Check", r.check],
    ],
  };
}

function ResultsTable({ rows }: { rows: KernelResult[] }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Variant</th>
            <th className="num">Time (ms)</th>
            <th className="num">Throughput</th>
            <th className="num">% peak</th>
            <th className="num">% cuBLAS</th>
            <th>Check</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.variant}>
              <td className="mono">{r.variant}</td>
              <td className="num">{formatNumber(r.ms, 3)}</td>
              <td className="num">
                {formatNumber(r.throughput)} {r.unit}
              </td>
              <td className="num">{formatNumber(r.percent_of_peak, 1)}</td>
              <td className="num">
                {r.percent_of_cublas === null ? "—" : formatNumber(r.percent_of_cublas, 1)}
              </td>
              <td>
                <CheckBadge check={r.check} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function KernelResults({ results, title }: { results: KernelResult[]; title: string }) {
  const sizes = [...new Set(results.map((r) => r.size))].sort((a, b) => a - b);
  const [size, setSize] = useState(sizes.at(-1) ?? 0);
  const [view, setView] = useState<View>("Chart");
  const rows = results.filter((r) => r.size === size);

  return (
    <>
      <div className="toolbar">
        <Segmented
          label={`${title} size`}
          options={sizes}
          value={size}
          onChange={setSize}
          format={(n) => `N = ${formatNumber(n)}`}
        />
        <Segmented label="View" options={VIEWS} value={view} onChange={setView} />
      </div>
      {view === "Chart" ? (
        <BarChart key={size} bars={rows.map(toBar)} caption={`${title} throughput by variant`} />
      ) : (
        <ResultsTable rows={rows} />
      )}
    </>
  );
}

function Legend() {
  return (
    <div className="legend">
      <span>
        <i /> Roboverse
      </span>
      <span>
        <i className="is-reference" /> Reference library
      </span>
    </div>
  );
}

export function Kernels() {
  const [kernel, setKernel] = useState(FP32[0]);
  const [, title, description] = KERNELS.find(([k]) => k === kernel) ?? FP32;
  const results = kernelResults.filter((r) => r.kernel === kernel);
  const triton = tritonFile?.results.filter((r) => r.kernel === kernel) ?? [];

  return (
    <div className="page">
      <div className="page-head">
        <span className="eyebrow">Measured, then verified</span>
        <h1>Kernels</h1>
      </div>

      <Segmented
        label="Kernel"
        options={KERNELS.map(([k]) => k)}
        value={kernel}
        onChange={setKernel}
        format={(k) => KERNELS.find(([key]) => key === k)?.[1] ?? k}
      />

      <section className="card" aria-labelledby="kernel-title">
        <div className="card-head">
          <div>
            <h2 id="kernel-title">{title}</h2>
            <p className="muted small">{description}</p>
          </div>
          <Legend />
        </div>
        <KernelResults key={kernel} results={results} title={title} />
      </section>

      {triton.length > 0 && (
        <section className="card" aria-labelledby="triton-title">
          <div className="card-head">
            <div>
              <h2 id="triton-title">CUDA vs Triton</h2>
              <p className="muted small">Same operation in CUDA C++, Triton and PyTorch</p>
            </div>
          </div>
          <KernelResults key={`triton-${kernel}`} results={triton} title={`${title} Triton`} />
        </section>
      )}
    </div>
  );
}
