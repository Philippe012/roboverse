# LLM kernels

Softmax, RMSNorm, INT4 GEMV and causal attention. Outputs are checked against double-precision CPU
references. Comparison with PyTorch is still to be added.

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-17, commit `28af8fb`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| softmax | two_pass | 1024 | 0.796 | 169 GB/s | 87.8 | - | PASS |
| softmax | online | 1024 | 0.798 | 168 GB/s | 87.6 | - | PASS |
| softmax | two_pass | 4096 | 1.001 | 134 GB/s | 69.8 | - | PASS |
| softmax | online | 4096 | 1.091 | 123 GB/s | 64.1 | - | PASS |
| softmax | two_pass | 32768 | 1.577 | 85 GB/s | 44.3 | - | PASS |
| softmax | online | 32768 | 1.194 | 112 GB/s | 58.6 | - | PASS |
| rmsnorm | norm | 1024 | 0.802 | 167 GB/s | 87.1 | - | PASS |
| rmsnorm | separate | 1024 | 1.983 | 135 GB/s | 70.5 | - | PASS |
| rmsnorm | fused | 1024 | 1.584 | 169 GB/s | 88.2 | - | PASS |
| rmsnorm | norm | 4096 | 0.968 | 139 GB/s | 72.2 | - | PASS |
| rmsnorm | separate | 4096 | 2.150 | 125 GB/s | 65.0 | - | PASS |
| rmsnorm | fused | 4096 | 1.957 | 137 GB/s | 71.4 | - | PASS |
| gemv_int4 | group_32 | 4096 | 0.065 | 146 GB/s | 76.2 | - | PASS |
| gemv_int4 | group_64 | 4096 | 0.063 | 142 GB/s | 73.9 | - | PASS |
| gemv_int4 | group_128 | 4096 | 0.060 | 143 GB/s | 74.6 | - | PASS |
| gemv_int4 | group_32 | 8192 | 0.231 | 163 GB/s | 85.1 | - | PASS |
| gemv_int4 | group_64 | 8192 | 0.225 | 159 GB/s | 82.6 | - | PASS |
| gemv_int4 | group_128 | 8192 | 0.215 | 161 GB/s | 83.9 | - | PASS |
| attention | causal | 512 | 0.282 | 954 GFLOP/s | 11.0 | - | PASS |
| attention | causal | 1024 | 0.852 | 1,262 GFLOP/s | 14.5 | - | PASS |
| attention | causal | 2048 | 2.971 | 1,446 GFLOP/s | 16.7 | - | PASS |
<!-- results:end -->

N is the row length for softmax and RMSNorm (2^24 elements in total), the matrix dimension for GEMV
and the sequence length for attention (8 heads of dimension 64). Bandwidth counts each input and
output array once, even when a kernel reads it twice. For GEMV it counts weights and scales only.

## Softmax

One block handles one row, and reductions use warp shuffles followed by one shared slot per warp.
`two_pass` finds the maximum, then the sum, then writes: three reads of the input. `online` keeps a
running maximum and rescales its sum when the maximum changes, which removes one read but evaluates
two exponentials per element.

The extra arithmetic only pays off when re-reading is expensive. At N = 32768 the rows in flight do
not fit in the 2 MB L2 cache and `online` is faster. At N = 1024 the two are level, and at N = 4096
`two_pass` is faster.

## RMSNorm

`norm` computes a root mean square per row and writes the scaled output. `separate` runs a residual
addition and then the norm. `fused` does both in one kernel, which accumulates the sum of squares
while it writes the residual and so avoids one pass over the sum.

## INT4 GEMV

Weights are symmetric INT4 with one FP16 scale per group of 32, 64 or 128. A warp owns four rows and
each thread takes 32 columns at a time: 16 bytes of weights per row, one scale per row, and one load
of `x` shared by the four rows. Nibbles are converted to FP32 in registers and never written back.

The kernel is limited by memory bandwidth, so larger groups run slightly sooner because they store
fewer scales, while bytes per second stay about the same.

## Causal attention

Each block computes 64 query rows of one head and walks over keys and values 32 rows at a time up to
the diagonal. Scores, probabilities and partial sums stay in shared memory and registers, so the
N x N score matrix is never written to VRAM. The online softmax rescales the accumulated output when
a tile raises a row's maximum. Throughput counts only the visible query-key pairs.

The kernel reaches a much smaller share of peak than GEMM. Its thread tile for scores is 4 x 2, so
six shared-memory reads feed eight multiply-adds, and the masked half of each diagonal tile is
computed and discarded.
