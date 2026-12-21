# Roboverse

CUDA kernels measured against hardware limits and vendor libraries on an RTX 3050 Ti Laptop GPU
(Ampere, `sm_86`, 4 GB).

## Quick start

Requires CUDA Toolkit 13.3, g++ 13 and Python 3.12 with `venv`.

```bash
python3 -m venv ~/.venvs/roboverse && source ~/.venvs/roboverse/bin/activate
pip install -r requirements-dev.txt
cmake -S . -B build -G Ninja && cmake --build build
pytest
./build/roboverse_bench --out results/all.json
```

Pass `-DCMAKE_CUDA_ARCHITECTURES=89` (for example) to target another GPU. GEMM variants are checked
against cuBLAS; cuBLAS and the other kernels are checked against double-precision CPU references.
The runner exits non-zero if any check fails and records whether the GPU was power-capped. Run it
with the laptop charger connected.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-17, commit `28af8fb`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| vector_add | scalar | 16777216 | 1.168 | 172 GB/s | 89.8 | - | PASS |
| gemm_fp32 | naive | 4096 | 256.588 | 536 GFLOP/s | 6.2 | 11.3 | PASS |
| gemm_fp32 | tiled | 4096 | 191.745 | 717 GFLOP/s | 8.3 | 15.2 | PASS |
| gemm_fp32 | regtile_1d | 4096 | 70.363 | 1,953 GFLOP/s | 22.5 | 41.3 | PASS |
| gemm_fp32 | regtile_2d | 4096 | 37.547 | 3,660 GFLOP/s | 42.2 | 77.5 | PASS |
| gemm_fp32 | vectorized | 4096 | 32.667 | 4,207 GFLOP/s | 48.5 | 89.0 | PASS |
| gemm_fp32 | async | 4096 | 29.805 | 4,611 GFLOP/s | 53.1 | 97.6 | PASS |
| gemm_fp32 | warp_tiled | 4096 | 30.842 | 4,456 GFLOP/s | 51.3 | 94.3 | PASS |
| gemm_fp32 | cublas | 4096 | 29.090 | 4,725 GFLOP/s | 54.4 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 4096 | 8.884 | 15,470 GFLOP/s | 44.6 | 90.6 | PASS |
| gemm_fp16 | cublas | 4096 | 8.048 | 17,077 GFLOP/s | 49.2 | 100.0 | PASS |
| softmax | two_pass | 4096 | 1.001 | 134 GB/s | 69.8 | - | PASS |
| softmax | online | 4096 | 1.091 | 123 GB/s | 64.1 | - | PASS |
| rmsnorm | norm | 4096 | 0.968 | 139 GB/s | 72.2 | - | PASS |
| rmsnorm | separate | 4096 | 2.150 | 125 GB/s | 65.0 | - | PASS |
| rmsnorm | fused | 4096 | 1.957 | 137 GB/s | 71.4 | - | PASS |
| gemv_int4 | group_32 | 4096 | 0.065 | 146 GB/s | 76.2 | - | PASS |
| gemv_int4 | group_64 | 4096 | 0.063 | 142 GB/s | 73.9 | - | PASS |
| gemv_int4 | group_128 | 4096 | 0.060 | 143 GB/s | 74.6 | - | PASS |
| gemv_int4 | group_32 | 8192 | 0.231 | 163 GB/s | 85.1 | - | PASS |
| gemv_int4 | group_64 | 8192 | 0.225 | 159 GB/s | 82.6 | - | PASS |
| gemv_int4 | group_128 | 8192 | 0.215 | 161 GB/s | 83.9 | - | PASS |
<!-- results:end -->

All sizes, the method and an explanation of each variant are in [docs/gemm.md](docs/gemm.md)
and [docs/llm_kernels.md](docs/llm_kernels.md).

## Layout

| Path | Contents |
|---|---|
| `include/roboverse/` | Error checks, RAII device buffers and events, timing |
| `kernels/` | GEMM variants from naive to `cp.async` and Tensor Cores, softmax, RMSNorm, INT4 GEMV, causal attention, vector add |
| `bench/` | Benchmark runner with JSON output |
| `tools/` | Device query and a minimal vector-add program, results table renderer |
| `tests/` | Correctness tests, and a check that published tables match `results/` |
| `docs/` | Write-ups |
| `results/` | Raw benchmark output |
