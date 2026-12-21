import shader from "./gemm.wgsl?raw";

const TILE = 64;
const SPOT_CHECKS = 512;
const FULL_CHECK_LIMIT = 512;
const FLOAT_EPSILON = 2 ** -23;

export interface GemmRun {
  n: number;
  medianMs: number;
  gflops: number;
  maxError: number;
  tolerance: number;
  passed: boolean;
}

export async function requestDevice(): Promise<{ device: GPUDevice; adapter: string }> {
  if (!("gpu" in navigator)) throw new Error("This browser does not support WebGPU.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter is available.");
  const device = await adapter.requestDevice();
  const info = adapter.info;
  return {
    device,
    adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(" "),
  };
}

function randomMatrix(n: number, seed: number): Float32Array {
  const values = new Float32Array(n * n);
  let state = seed;
  for (let i = 0; i < values.length; i++) {
    state = (state * 1664525 + 1013904223) >>> 0;
    values[i] = (state / 2 ** 32) * 2 - 1;
  }
  return values;
}

/** Compares sampled entries, or all of them for small n, with a double-precision product. */
function maxError(a: Float32Array, b: Float32Array, c: Float32Array, n: number): number {
  const total = n * n;
  const checks = n <= FULL_CHECK_LIMIT ? total : SPOT_CHECKS;
  let worst = 0;
  for (let s = 0; s < checks; s++) {
    const index = checks === total ? s : Math.floor((s * 2654435761) % total);
    const row = Math.floor(index / n);
    const col = index % n;
    let sum = 0;
    for (let k = 0; k < n; k++) sum += (a[row * n + k] as number) * (b[k * n + col] as number);
    const error = Math.abs(sum - (c[index] as number));
    if (Number.isNaN(error)) return Infinity;
    worst = Math.max(worst, error);
  }
  return worst;
}

export async function runGemm(device: GPUDevice, n: number, repeats = 10): Promise<GemmRun> {
  const a = randomMatrix(n, 1);
  const b = randomMatrix(n, 2);
  const bytes = a.byteLength;
  const storage = (data: Float32Array) => {
    const buffer = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const bufferA = storage(a);
  const bufferB = storage(b);
  const bufferC = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const params = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(params, 0, new Uint32Array([n, 0, 0, 0]));

  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: shader }), entryPoint: "main" },
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [bufferA, bufferB, bufferC, params].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  });
  const groups = Math.ceil(n / TILE);

  const dispatch = async (count: number) => {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    for (let i = 0; i < count; i++) pass.dispatchWorkgroups(groups, groups);
    pass.end();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  };

  await dispatch(2);
  const samples: number[] = [];
  for (let i = 0; i < 5; i++) {
    const start = performance.now();
    await dispatch(repeats);
    samples.push((performance.now() - start) / repeats);
  }
  samples.sort((x, y) => x - y);
  const medianMs = samples[Math.floor(samples.length / 2)] as number;

  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(bufferC, 0, readback, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const c = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  [bufferA, bufferB, bufferC, readback, params].forEach((buffer) => buffer.destroy());

  const error = maxError(a, b, c, n);
  const tolerance = 2 * n * FLOAT_EPSILON;
  return {
    n,
    medianMs,
    gflops: (2 * n ** 3) / medianMs / 1e6,
    maxError: error,
    tolerance,
    passed: error <= tolerance,
  };
}
