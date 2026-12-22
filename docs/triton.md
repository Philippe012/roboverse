# Triton

The same operations written in OpenAI Triton (`python/roboverse/triton_ops.py`) and timed next to
the CUDA kernels and PyTorch by `bench/compare_triton.py`.

## Method

- Times are medians from `triton.testing.do_bench`. Each result is checked before it is timed.
- FP32 GEMMs are compared with a float64 product, tolerance `2 * N * epsilon`. Triton uses full FP32
  multiply-adds (`input_precision="ieee"`), not TF32, and TF32 is off for PyTorch.
- FP16 GEMMs are compared with cuBLAS at the same tolerance, as in the C++ runner. cuBLAS is
  compared with float64 at twice that tolerance: all three FP16 implementations land on the same
  error against float64, because Ampere Tensor Cores truncate rather than round when they add
  FP32 partial sums.
- Softmax and RMSNorm use 2^24 elements split into rows of N columns. INT4 GEMV is N x N with
  group size 128.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.2, 2026-12-22, commit `48c2449`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| gemm_fp32 | cuda_async | 1024 | 0.481 | 4,461 GFLOP/s | 51.4 | 79.1 | PASS |
| gemm_fp32 | triton | 1024 | 0.385 | 5,578 GFLOP/s | 64.3 | 98.9 | PASS |
| gemm_fp32 | cublas | 1024 | 0.381 | 5,638 GFLOP/s | 65.0 | 100.0 | PASS |
| gemm_fp16 | cuda_tensor_core | 1024 | 0.159 | 13,530 GFLOP/s | 39.0 | 100.6 | PASS |
| gemm_fp16 | triton | 1024 | 0.130 | 16,513 GFLOP/s | 47.6 | 122.8 | PASS |
| gemm_fp16 | cublas | 1024 | 0.160 | 13,443 GFLOP/s | 38.7 | 100.0 | PASS |
| gemm_fp32 | cuda_async | 2048 | 3.469 | 4,952 GFLOP/s | 57.1 | 95.7 | PASS |
| gemm_fp32 | triton | 2048 | 3.252 | 5,282 GFLOP/s | 60.9 | 102.1 | PASS |
| gemm_fp32 | cublas | 2048 | 3.322 | 5,172 GFLOP/s | 59.6 | 100.0 | PASS |
| gemm_fp16 | cuda_tensor_core | 2048 | 1.032 | 16,643 GFLOP/s | 47.9 | 101.7 | PASS |
| gemm_fp16 | triton | 2048 | 1.002 | 17,137 GFLOP/s | 49.4 | 104.7 | PASS |
| gemm_fp16 | cublas | 2048 | 1.050 | 16,360 GFLOP/s | 47.1 | 100.0 | PASS |
| gemm_fp32 | cuda_async | 4096 | 29.639 | 4,637 GFLOP/s | 53.4 | 98.2 | PASS |
| gemm_fp32 | triton | 4096 | 27.562 | 4,987 GFLOP/s | 57.5 | 105.6 | PASS |
| gemm_fp32 | cublas | 4096 | 29.102 | 4,723 GFLOP/s | 54.4 | 100.0 | PASS |
| gemm_fp16 | cuda_tensor_core | 4096 | 8.602 | 15,978 GFLOP/s | 46.0 | 92.0 | PASS |
| gemm_fp16 | triton | 4096 | 8.377 | 16,407 GFLOP/s | 47.3 | 94.4 | PASS |
| gemm_fp16 | cublas | 4096 | 7.910 | 17,374 GFLOP/s | 50.1 | 100.0 | PASS |
| softmax | cuda_online | 1024 | 0.800 | 168 GB/s | 87.4 | - | PASS |
| softmax | triton | 1024 | 0.931 | 144 GB/s | 75.1 | - | PASS |
| softmax | torch | 1024 | 0.790 | 170 GB/s | 88.5 | - | PASS |
| rmsnorm | cuda | 1024 | 0.805 | 167 GB/s | 86.8 | - | PASS |
| rmsnorm | triton | 1024 | 0.908 | 148 GB/s | 77.0 | - | PASS |
| rmsnorm | torch | 1024 | 0.922 | 146 GB/s | 75.8 | - | PASS |
| softmax | cuda_online | 4096 | 1.138 | 118 GB/s | 61.4 | - | PASS |
| softmax | triton | 4096 | 1.046 | 128 GB/s | 66.9 | - | PASS |
| softmax | torch | 4096 | 0.786 | 171 GB/s | 88.9 | - | PASS |
| rmsnorm | cuda | 4096 | 0.971 | 138 GB/s | 72.0 | - | PASS |
| rmsnorm | triton | 4096 | 1.143 | 117 GB/s | 61.2 | - | PASS |
| rmsnorm | torch | 4096 | 1.180 | 114 GB/s | 59.2 | - | PASS |
| softmax | cuda_online | 32768 | 1.196 | 112 GB/s | 58.4 | - | PASS |
| softmax | triton | 32768 | 1.182 | 114 GB/s | 59.1 | - | PASS |
| softmax | torch | 32768 | 1.528 | 88 GB/s | 45.7 | - | PASS |
| rmsnorm | cuda | 32768 | 1.198 | 112 GB/s | 58.3 | - | PASS |
| rmsnorm | triton | 32768 | 1.197 | 112 GB/s | 58.4 | - | PASS |
| rmsnorm | torch | 32768 | 1.197 | 112 GB/s | 58.4 | - | PASS |
| gemv_int4 | cuda | 4096 | 0.066 | 133 GB/s | 69.0 | - | PASS |
| gemv_int4 | triton | 4096 | 0.167 | 52 GB/s | 27.1 | - | PASS |
| gemv_int4 | cuda | 8192 | 0.218 | 159 GB/s | 82.8 | - | PASS |
| gemv_int4 | triton | 8192 | 0.638 | 54 GB/s | 28.3 | - | PASS |
<!-- results:end -->

## Observations

- **GEMM.** Triton's autotuned FP32 GEMM is faster than both the hand-written CUDA kernel and
  cuBLAS at N = 2048 and 4096, and its FP16 GEMM is within a few percent of cuBLAS. Tile shape,
  software pipelining and shared-memory layout are chosen by the compiler, which removes the bank
  conflicts that limit the CUDA FP32 kernels (see [gemm.md](gemm.md)).
- **Softmax and RMSNorm.** All three implementations are memory-bound and land close together for
  rows of 32768. For rows of 1024 and 4096 PyTorch's softmax is the fastest; the CUDA and Triton
  versions give each row its own block and read it twice, once for the maximum and sum and once
  to write the output. The CUDA RMSNorm is the fastest of the three at 1024 and 4096.
- **INT4 GEMV.** The Triton version reaches about a third of the CUDA kernel's bandwidth. It
  unpacks nibbles into a three-dimensional block and reduces it, which costs registers and
  instructions; the CUDA kernel unpacks eight values at a time inside a single dot product and
  shares each loaded slice of `x` across four rows.
