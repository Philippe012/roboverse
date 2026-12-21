import { useState } from "react";

import { type Bar, BarChart } from "../components/BarChart";
import { CheckBadge } from "../components/Stat";
import { formatNumber, type KernelResult, kernelResults, tritonFile } from "../lib/results";

type KernelInfo = [key: string, title: string, description: string];

const FP32: KernelInfo = [
  "gemm_fp32",
  "FP32 GEMM",
  "Square matrix multiply, N x N. Compared with cublasSgemm.",
];
const KERNELS: KernelInfo[] = [
  FP32,
  ["gemm_fp16", "FP16 GEMM", "Tensor Cores with FP32 accumulation. Compared with cublasGemmEx."],
  ["gemv_int4", "INT4 GEMV", "Weight-only quantized matrix-vector product, N x N weights."],
  ["softmax", "Softmax", "Row softmax over 2^24 elements; N is the row length."],
  ["rmsnorm", "RMSNorm", "Row RMSNorm, alone and fused with the residual add."],
  [
    "attention",
    "Attention",
    "Causal attention forward, head dimension 64; N is the sequence length.",
  ],
];

const REFERENCES = new Set(["cublas", "cutlass", "torch"]);

type View = "Chart" | "Table";
const VIEWS: View[] = ["Chart", "Table"];

function toBar(r: KernelResult): Bar {
  return {
    label: r.variant,
    value: r.throughput,
    display: `${formatNumber(r.throughput)} ${r.unit}`,
    reference: REFERENCES.has(r.variant),
    details: [
      ["Time", `${formatNumber(r.ms, 3)} ms`],
      ["% of peak", `${formatNumber(r.percent_of_peak, 1)}%`],
      [
        "% of cuBLAS",
        r.percent_of_cublas === null ? "-" : `${formatNumber(r.percent_of_cublas, 1)}%`,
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
            <th className="num">% of peak</th>
            <th className="num">% of cuBLAS</th>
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
                {r.percent_of_cublas === null ? "-" : formatNumber(r.percent_of_cublas, 1)}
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

function Segmented<T extends string | number>({
  label,
  options,
  value,
  onChange,
  format = String,
}: {
  label: string;
  options: T[];
  value: T;
  onChange: (value: T) => void;
  format?: (value: T) => string;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option}
          type="button"
          aria-pressed={option === value}
          onClick={() => onChange(option)}
        >
          {format(option)}
        </button>
      ))}
    </div>
  );
}

function KernelSection({ results, title }: { results: KernelResult[]; title: string }) {
  const sizes = [...new Set(results.map((r) => r.size))].sort((a, b) => a - b);
  const [size, setSize] = useState(sizes.at(-1) ?? 0);
  const [view, setView] = useState<View>("Chart");
  const rows = results.filter((r) => r.size === (sizes.includes(size) ? size : sizes.at(-1)));

  return (
    <>
      <div className="toolbar">
        <Segmented
          label={`${title} size`}
          options={sizes}
          value={size}
          onChange={setSize}
          format={(n) => `N=${n}`}
        />
        <Segmented label="View" options={VIEWS} value={view} onChange={setView} />
      </div>
      {view === "Chart" ? (
        <BarChart bars={rows.map(toBar)} caption={`${title} throughput by variant`} />
      ) : (
        <ResultsTable rows={rows} />
      )}
    </>
  );
}

export function Kernels() {
  const [kernel, setKernel] = useState(FP32[0]);
  const [, title, description] = KERNELS.find(([k]) => k === kernel) ?? FP32;
  const results = kernelResults.filter((r) => r.kernel === kernel);
  const triton = tritonFile?.results.filter((r) => r.kernel === kernel) ?? [];

  return (
    <div className="page">
      <div className="page-header">
        <h1>Kernels</h1>
        <p>
          Every variant, from the first naive version to the fastest, with the vendor library beside
          it in gray. Hover or focus a bar for timing, efficiency and the correctness result.
        </p>
      </div>

      <Segmented
        label="Kernel"
        options={KERNELS.map(([k]) => k)}
        value={kernel}
        onChange={setKernel}
        format={(k) => KERNELS.find(([key]) => key === k)?.[1] ?? k}
      />

      <section className="card" aria-labelledby="kernel-title">
        <div className="card-header">
          <h2 id="kernel-title">{title}</h2>
          <p>{description}</p>
        </div>
        {results.length ? (
          <KernelSection key={kernel} results={results} title={title} />
        ) : (
          <p className="muted">No measured results yet.</p>
        )}
      </section>

      {triton.length > 0 && (
        <section className="card" aria-labelledby="triton-title">
          <div className="card-header">
            <h2 id="triton-title">CUDA and Triton</h2>
            <p>The same operation written in CUDA C++, in Triton, and in PyTorch or cuBLAS.</p>
          </div>
          <KernelSection key={`triton-${kernel}`} results={triton} title={`${title}, Triton`} />
        </section>
      )}
    </div>
  );
}
