export interface Environment {
  timestamp: string;
  git_commit: string;
  gpu: string;
  driver: string;
  cuda: string;
  peak_fp32_gflops: number;
  peak_fp16_tensor_gflops: number;
  peak_bandwidth_gbs: number;
  power_limit_w: number | null;
}

export interface KernelResult {
  kernel: string;
  variant: string;
  size: number;
  ms: number;
  throughput: number;
  unit: string;
  percent_of_peak: number;
  percent_of_cublas: number | null;
  check: "PASS" | "FAIL";
}

export interface ResultsFile {
  name: string;
  environment: Environment;
  results: KernelResult[];
}

export interface ServingRun {
  concurrency: number;
  requests: number;
  completed: number;
  failed: number;
  throughput_tokens_per_s: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  ttft_p50_ms: number;
}

export interface ServingFile {
  name: string;
  model: string;
  prompt_tokens_per_s: number;
  decode_tokens_per_s: number;
  decode_ceiling_tokens_per_s: number;
  vram_used_mib: number;
  ttft_ms: number;
  load: ServingRun[];
}

const files = import.meta.glob<Omit<ResultsFile, "name">>("../../../results/*.json", {
  eager: true,
  import: "default",
});

function byName<T>(predicate: (name: string, data: unknown) => boolean): (T & { name: string })[] {
  return Object.entries(files)
    .map(([path, data]) => ({ name: path.split("/").pop() ?? path, data }))
    .filter(({ name, data }) => predicate(name, data))
    .sort((a, b) => a.name.localeCompare(b.name))
    .map(({ name, data }) => ({ ...(data as T), name }));
}

const kernelFiles = byName<ResultsFile>(
  (name, data) => Array.isArray((data as ResultsFile).results) && !name.includes("triton"),
);

/** The latest kernel run per (kernel, variant, size), newest file wins. */
export const kernelResults: KernelResult[] = (() => {
  const latest = new Map<string, KernelResult>();
  for (const file of kernelFiles) {
    for (const r of file.results) latest.set(`${r.kernel}/${r.variant}/${r.size}`, r);
  }
  return [...latest.values()];
})();

export const latestKernelFile: ResultsFile | undefined = kernelFiles.at(-1);

export const tritonFile: ResultsFile | undefined = byName<ResultsFile>((name) =>
  name.includes("triton"),
).at(-1);

export const servingFile: ServingFile | undefined = byName<ServingFile>((name) =>
  name.includes("serving"),
).at(-1);

export function find(kernel: string, variant: string, size: number): KernelResult | undefined {
  return kernelResults.find((r) => r.kernel === kernel && r.variant === variant && r.size === size);
}

export function formatNumber(value: number, digits = 0): string {
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}
