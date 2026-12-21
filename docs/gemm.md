# GEMM

`C = A * B` for square row-major matrices. Each variant lives in its own file under `kernels/gemm/`.

## Method

- Each figure is the median of five batches of ten launches, timed with CUDA events after 200 ms of
  warm-up. Throughput counts `2 * N^3` operations.
- Outputs are compared element by element with cuBLAS. cuBLAS is compared with a double-precision CPU
  product at 256 random positions. The absolute tolerance is `2 * N * epsilon` for inputs in [-1, 1].
- The output buffer is filled with NaN before each variant, so unwritten elements fail the check.
- Percent of peak uses the advertised boost clock (1695 MHz): 8,678 GFLOP/s for FP32 and
  34,714 GFLOP/s for FP16 Tensor Cores. Under load the card sits at its 80 W power limit and the
  clock moves, so cuBLAS does not reach these figures either.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-17, commit `bd0b36f`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| vector_add | scalar | 16777216 | 1.166 | 173 GB/s | 89.9 | - | PASS |
| gemm_fp32 | naive | 1000 | 3.690 | 542 GFLOP/s | 6.2 | 11.4 | PASS |
| gemm_fp32 | tiled | 1000 | 2.816 | 710 GFLOP/s | 8.2 | 15.0 | PASS |
| gemm_fp32 | regtile_1d | 1000 | 1.062 | 1,883 GFLOP/s | 21.7 | 39.6 | PASS |
| gemm_fp32 | regtile_2d | 1000 | 0.690 | 2,899 GFLOP/s | 33.4 | 61.1 | PASS |
| gemm_fp32 | vectorized | 1000 | 0.514 | 3,895 GFLOP/s | 44.9 | 82.0 | PASS |
| gemm_fp32 | async | 1000 | 0.500 | 4,002 GFLOP/s | 46.1 | 84.3 | PASS |
| gemm_fp32 | warp_tiled | 1000 | 0.523 | 3,827 GFLOP/s | 44.1 | 80.6 | PASS |
| gemm_fp32 | cublas | 1000 | 0.421 | 4,749 GFLOP/s | 54.7 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 1000 | 0.164 | 12,222 GFLOP/s | 35.2 | 95.8 | PASS |
| gemm_fp16 | cublas | 1000 | 0.157 | 12,758 GFLOP/s | 36.8 | 100.0 | PASS |
| gemm_fp32 | naive | 2048 | 32.029 | 536 GFLOP/s | 6.2 | 11.0 | PASS |
| gemm_fp32 | tiled | 2048 | 23.760 | 723 GFLOP/s | 8.3 | 14.8 | PASS |
| gemm_fp32 | regtile_1d | 2048 | 8.980 | 1,913 GFLOP/s | 22.0 | 39.1 | PASS |
| gemm_fp32 | regtile_2d | 2048 | 4.805 | 3,576 GFLOP/s | 41.2 | 73.0 | PASS |
| gemm_fp32 | vectorized | 2048 | 4.112 | 4,178 GFLOP/s | 48.1 | 85.3 | PASS |
| gemm_fp32 | async | 2048 | 3.725 | 4,612 GFLOP/s | 53.1 | 94.2 | PASS |
| gemm_fp32 | warp_tiled | 2048 | 3.820 | 4,498 GFLOP/s | 51.8 | 91.9 | PASS |
| gemm_fp32 | cublas | 2048 | 3.509 | 4,896 GFLOP/s | 56.4 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 2048 | 1.085 | 15,840 GFLOP/s | 45.6 | 99.3 | PASS |
| gemm_fp16 | cublas | 2048 | 1.077 | 15,945 GFLOP/s | 45.9 | 100.0 | PASS |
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

## Variants

The explanations below come from the code, compiler register counts and timings. Nsight Compute
metrics (occupancy, bank conflicts, L2 hit rate) have not been collected yet.

### naive, tiled, regtile_1d

`naive` reads both operands from VRAM for every multiply. `tiled` loads 16 x 16 tiles into shared
memory, so each loaded value is reused 16 times. `regtile_1d` has each thread compute eight outputs,
which reuses each value of B from a register.

### regtile_2d

Each thread computes an 8 x 8 tile, so 16 shared-memory reads feed 64 multiply-adds instead of nine
feeding eight. The block grows to 128 x 128 x 16, which also cuts global traffic per operation.

### vectorized

Global loads and stores move 16 bytes at a time, and A is stored transposed in shared memory. A
thread's eight values of A then come from two `float4` reads at consecutive addresses, where
`regtile_2d` strides over rows and lands in conflicting banks. When `N` is not a multiple of four,
rows are not 16-byte aligned and the kernel uses scalar global accesses.

### async

`cp.async` copies the next pair of tiles into a second shared-memory buffer while the current pair is
being multiplied, so load latency overlaps with compute. The copy goes straight to shared memory and
cannot transpose, so A stays row-major with four floats of skew per thread tile to separate banks.
One barrier per step is enough: it publishes the new tiles and guarantees the old ones are no longer
in use.

### warp_tiled

The same kernel with a different thread map: each warp covers a compact 32 x 64 tile instead of an
8-row strip across the block. It is slightly slower than `async` here. The strip layout reads only
two distinct thread rows of A per warp, and at 148 to 167 registers per thread both versions fit a
single 256-thread block per SM, so the new map has no occupancy to gain.

### tensor_core

FP16 inputs with FP32 accumulation through the WMMA API. Each of four warps owns a 64 x 64 tile built
from 16 x 16 x 16 fragments, with the same double buffering as `async`. The reference is
`cublasGemmEx` with the same input, compute and output types. Odd `N` cannot use `cp.async`, which
needs 4-byte alignment, and falls back to synchronous loads.
