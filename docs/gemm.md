# GEMM

`C = A * B` for square row-major matrices. Each variant lives in its own file under `kernels/gemm/`.

## Method

- Each figure is the median of five batches of ten launches, timed with CUDA events after 200 ms of
  warm-up. Throughput counts `2 * N^3` operations.
- Outputs are compared element by element with cuBLAS, including the CUTLASS reference kernels. cuBLAS is compared with a double-precision CPU
  product at 256 random positions. The absolute tolerance is `2 * N * epsilon` for inputs in [-1, 1].
- The output buffer is filled with NaN before each variant, so unwritten elements fail the check.
- Percent of peak uses the advertised boost clock (1695 MHz): 8,678 GFLOP/s for FP32 and
  34,714 GFLOP/s for FP16 Tensor Cores. Under load the card sits at its 80 W power limit and the
  clock moves, so cuBLAS does not reach these figures either.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-21, commit `46f704d-dirty`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| gemm_fp32 | naive | 1000 | 3.704 | 540 GFLOP/s | 6.2 | 12.0 | PASS |
| gemm_fp32 | tiled | 1000 | 2.865 | 698 GFLOP/s | 8.0 | 15.5 | PASS |
| gemm_fp32 | regtile_1d | 1000 | 1.069 | 1,870 GFLOP/s | 21.5 | 41.5 | PASS |
| gemm_fp32 | regtile_2d | 1000 | 0.694 | 2,883 GFLOP/s | 33.2 | 64.0 | PASS |
| gemm_fp32 | vectorized | 1000 | 0.516 | 3,874 GFLOP/s | 44.6 | 86.0 | PASS |
| gemm_fp32 | async | 1000 | 0.514 | 3,894 GFLOP/s | 44.9 | 86.5 | PASS |
| gemm_fp32 | warp_tiled | 1000 | 0.532 | 3,757 GFLOP/s | 43.3 | 83.5 | PASS |
| gemm_fp32 | cutlass | 1000 | 0.436 | 4,587 GFLOP/s | 52.9 | 101.9 | PASS |
| gemm_fp32 | cublas | 1000 | 0.444 | 4,503 GFLOP/s | 51.9 | 100.0 | PASS |
| gemm_fp32 | naive | 2048 | 32.193 | 534 GFLOP/s | 6.1 | 11.0 | PASS |
| gemm_fp32 | tiled | 2048 | 23.863 | 720 GFLOP/s | 8.3 | 14.8 | PASS |
| gemm_fp32 | regtile_1d | 2048 | 8.916 | 1,927 GFLOP/s | 22.2 | 39.6 | PASS |
| gemm_fp32 | regtile_2d | 2048 | 4.816 | 3,568 GFLOP/s | 41.1 | 73.2 | PASS |
| gemm_fp32 | vectorized | 2048 | 4.119 | 4,171 GFLOP/s | 48.1 | 85.6 | PASS |
| gemm_fp32 | async | 2048 | 3.745 | 4,588 GFLOP/s | 52.9 | 94.2 | PASS |
| gemm_fp32 | warp_tiled | 2048 | 3.854 | 4,457 GFLOP/s | 51.4 | 91.5 | PASS |
| gemm_fp32 | cutlass | 2048 | 3.260 | 5,270 GFLOP/s | 60.7 | 108.2 | PASS |
| gemm_fp32 | cublas | 2048 | 3.527 | 4,871 GFLOP/s | 56.1 | 100.0 | PASS |
| gemm_fp32 | naive | 4096 | 258.194 | 532 GFLOP/s | 6.1 | 11.3 | PASS |
| gemm_fp32 | tiled | 4096 | 192.362 | 714 GFLOP/s | 8.2 | 15.2 | PASS |
| gemm_fp32 | regtile_1d | 4096 | 70.378 | 1,953 GFLOP/s | 22.5 | 41.5 | PASS |
| gemm_fp32 | regtile_2d | 4096 | 37.602 | 3,655 GFLOP/s | 42.1 | 77.6 | PASS |
| gemm_fp32 | vectorized | 4096 | 32.706 | 4,202 GFLOP/s | 48.4 | 89.3 | PASS |
| gemm_fp32 | async | 4096 | 29.970 | 4,586 GFLOP/s | 52.8 | 97.4 | PASS |
| gemm_fp32 | warp_tiled | 4096 | 30.973 | 4,437 GFLOP/s | 51.1 | 94.3 | PASS |
| gemm_fp32 | cutlass | 4096 | 26.319 | 5,222 GFLOP/s | 60.2 | 110.9 | PASS |
| gemm_fp32 | cublas | 4096 | 29.194 | 4,708 GFLOP/s | 54.2 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 1000 | 0.169 | 11,852 GFLOP/s | 34.1 | 95.4 | PASS |
| gemm_fp16 | cutlass | 1000 | 0.156 | 12,858 GFLOP/s | 37.0 | 103.5 | PASS |
| gemm_fp16 | cublas | 1000 | 0.161 | 12,427 GFLOP/s | 35.8 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 2048 | 1.108 | 15,512 GFLOP/s | 44.7 | 98.3 | PASS |
| gemm_fp16 | cutlass | 2048 | 1.051 | 16,347 GFLOP/s | 47.1 | 103.6 | PASS |
| gemm_fp16 | cublas | 2048 | 1.089 | 15,773 GFLOP/s | 45.4 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 4096 | 8.918 | 15,412 GFLOP/s | 44.4 | 91.0 | PASS |
| gemm_fp16 | cutlass | 4096 | 8.351 | 16,458 GFLOP/s | 47.4 | 97.2 | PASS |
| gemm_fp16 | cublas | 4096 | 8.116 | 16,934 GFLOP/s | 48.8 | 100.0 | PASS |
<!-- results:end -->

## Profile

Nsight Compute, one launch of each variant at N = 4096. "Shared wavefronts per load" is the number
of shared-memory passes each warp-wide load needs; more than the minimum means bank conflicts. The
ratio is not comparable between the FP32 and Tensor Core kernels, which load shared memory in
different shapes. Nsight Compute fixes the clocks while it measures, so its times are a little
longer than the benchmark's.

<!-- profile:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, Nsight Compute 2026.2.1.0, N=4096, 2026-12-21, commit `46f704d`.

| Kernel | Variant | Time (ms) | Registers | Occupancy % | Shared wavefronts per load | L2 hit % | DRAM % | SM % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gemm_fp32 | cublas | 25.92 | 122 | 33.2 | 1.98 | 83.1 | 44.8 | 74.8 |
| gemm_fp32 | naive | 259.25 | 40 | 99.9 | - | 50.0 | 35.1 | 98.9 |
| gemm_fp32 | tiled | 195.62 | 38 | 99.9 | 1.20 | 48.9 | 47.1 | 97.2 |
| gemm_fp32 | regtile_1d | 71.18 | 60 | 66.5 | 1.67 | 46.6 | 34.4 | 78.0 |
| gemm_fp32 | regtile_2d | 37.17 | 168 | 16.7 | 5.00 | 52.2 | 33.4 | 53.6 |
| gemm_fp32 | vectorized | 30.71 | 128 | 33.2 | 5.00 | 48.0 | 40.2 | 59.8 |
| gemm_fp32 | async | 27.35 | 167 | 16.7 | 4.78 | 45.1 | 47.6 | 64.8 |
| gemm_fp32 | warp_tiled | 28.35 | 148 | 16.7 | 4.78 | 42.7 | 48.0 | 62.9 |
| gemm_fp32 | cutlass | 23.35 | 122 | 33.1 | 2.00 | 83.1 | 53.7 | 86.7 |
| gemm_fp16 | cublas | 8.28 | 218 | 16.6 | 261.00 | 47.4 | 62.4 | 47.8 |
| gemm_fp16 | tensor_core | 8.73 | 224 | 16.5 | 16.45 | 45.2 | 76.6 | 45.2 |
| gemm_fp16 | cutlass | 8.18 | 228 | 16.5 | 20.15 | 69.4 | 82.6 | 48.4 |
<!-- profile:end -->

## Variants

### naive

Every thread reads a full row of A and column of B from memory. The profiler shows 99.9% occupancy
and 98.9% SM throughput, but that throughput is load instructions, not arithmetic: each
multiply-add needs two loads, so the kernel runs at 6% of the FP32 peak.

### tiled

16 x 16 tiles are staged in shared memory, so each value loaded from VRAM is used 16 times. Global
traffic falls, but every multiply-add still needs two shared-memory loads, which keeps the load
pipe saturated (97% SM throughput) and the gain to 1.3x.

### regtile_1d

Each thread computes eight outputs of a column and keeps the shared B value in a register across
them. Shared loads per multiply-add drop from 2 to 1.125, and the time falls 2.7x. Registers rise
from 38 to 60 per thread and occupancy drops to 67%, which costs nothing here because the kernel is
limited by shared-memory bandwidth, not latency.

### regtile_2d

Each thread computes an 8 x 8 tile from 16 shared loads per step instead of nine for eight, and
the block grows to 128 x 128 x 16. Shared load instructions fall 6x against `regtile_1d` and the
time halves. At 168 registers per thread only one 256-thread block fits per SM (17% occupancy), so
the kernel depends on instruction-level parallelism within each thread to hide latency.

### vectorized

Global loads and stores move 16 bytes at a time, and A is stored transposed in shared memory, so a
thread's eight values of A come from two `float4` reads. Register use falls from 168 to 128, which
doubles occupancy to 33%, and DRAM throughput rises from 33% to 40%; the time improves 17%. When
`N` is not a multiple of four the kernel falls back to scalar global accesses.

### async

`cp.async` copies the next pair of tiles into a second shared-memory buffer while the current pair
is multiplied. The copy cannot transpose, so A stays row-major with four floats of skew per thread
tile. Occupancy is back to 17% (167 registers), yet the kernel is 11% faster than `vectorized`
because the next tile is already in shared memory when the current one is finished, and it reaches
95-97% of cuBLAS at N = 2048 and 4096.

### warp_tiled

The same kernel with each warp covering a compact 32 x 64 tile instead of an 8-row strip. It uses
fewer registers (148) but still fits only one block per SM, and its L2 hit rate is lower (43% against
45%). It is 2-4% slower than `async` here.

### What limits the FP32 kernels

The four kernels with 8 x 8 thread tiles need 4.8 to 5.0 shared-memory wavefronts per load
instruction; cuBLAS and CUTLASS need 2.0. Threads that read neighboring columns of B sit 32 bytes
apart, so a warp's 128-bit loads hit each bank twice. Interleaving the columns a thread owns (thread
`t` reading columns `4t` and `4t + 64` instead of `8t` to `8t + 7`) would remove the conflict and is
the next change to make.

### cutlass

CUTLASS 4.9.0 with its default Ampere SIMT configuration (128 x 128 x 8 tiles, three stages) and,
for FP16, a 128 x 128 x 32 Tensor Core tile; the default 256 x 128 Tensor Core tile needs more
shared memory than `sm_86` has. On this GPU the SIMT kernel is 8-11% faster than `cublasSgemm` at
N = 2048 and 4096: it keeps 33% occupancy at 122 registers, needs 2.0 wavefronts per shared load,
and reaches an 83% L2 hit rate against 45% for `async`.

### tensor_core

FP16 inputs with FP32 accumulation through the WMMA API. Each of four warps owns a 64 x 64 tile
built from 16 x 16 x 16 fragments, with the same double buffering as `async`. The reference is
`cublasGemmEx` with the same input, compute and output types. The kernel is within 1% of cuBLAS at
N = 2048 and reaches 90% at 4096, where cuBLAS and CUTLASS hold a higher L2 hit rate (47-69%
against 45%). Odd `N` cannot use `cp.async`, which needs 4-byte alignment, and falls back to
synchronous loads.
