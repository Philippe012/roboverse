# Roboverse

CUDA kernels measured against hardware limits and vendor libraries on an RTX 3050 Ti Laptop GPU
(Ampere, `sm_86`, 4 GB).

## Build and run

Requires CUDA Toolkit 13.3 and g++ 13.

```bash
make -j
./build/check_device
./build/roboverse_bench --sizes 1000,2048,4096 --out results/gemm.json
```

The runner checks every kernel against cuBLAS, and cuBLAS against a double-precision CPU product.
It exits non-zero if any check fails, and records whether the GPU was power-capped. Run it with the
laptop charger connected.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-17, commit `bd0b36f`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| vector_add | scalar | 16777216 | 1.166 | 173 GB/s | 89.9 | - | PASS |
| gemm_fp32 | naive | 4096 | 257.260 | 534 GFLOP/s | 6.2 | 11.3 | PASS |
| gemm_fp32 | tiled | 4096 | 192.063 | 716 GFLOP/s | 8.2 | 15.1 | PASS |
| gemm_fp32 | regtile_1d | 4096 | 70.657 | 1,945 GFLOP/s | 22.4 | 41.1 | PASS |
| gemm_fp32 | regtile_2d | 4096 | 37.722 | 3,644 GFLOP/s | 42.0 | 76.9 | PASS |
| gemm_fp32 | vectorized | 4096 | 32.689 | 4,204 GFLOP/s | 48.4 | 88.8 | PASS |
| gemm_fp32 | async | 4096 | 29.797 | 4,613 GFLOP/s | 53.1 | 97.4 | PASS |
| gemm_fp32 | warp_tiled | 4096 | 30.869 | 4,452 GFLOP/s | 51.3 | 94.0 | PASS |
| gemm_fp32 | cublas | 4096 | 29.012 | 4,737 GFLOP/s | 54.6 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 4096 | 8.932 | 15,388 GFLOP/s | 44.3 | 90.5 | PASS |
| gemm_fp16 | cublas | 4096 | 8.082 | 17,005 GFLOP/s | 49.0 | 100.0 | PASS |
<!-- results:end -->

All sizes, the method and an explanation of each variant are in [docs/gemm.md](docs/gemm.md).

## Layout

| Path | Contents |
|---|---|
| `include/roboverse/` | Error checks, RAII device buffers and events, timing |
| `kernels/` | GEMM variants from naive to `cp.async` and Tensor Cores, vector add |
| `bench/` | Benchmark runner with JSON output |
| `tools/` | Device query and a minimal vector-add program, results table renderer |
| `docs/` | Write-ups |
| `results/` | Raw benchmark output |
