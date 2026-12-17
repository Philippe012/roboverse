# Roboverse

CUDA kernels measured against hardware limits and vendor libraries on an RTX 3050 Ti Laptop GPU
(Ampere, `sm_86`, 4 GB).

## Build and run

Requires CUDA Toolkit 13.3 and g++ 13.

```bash
make -j
./build/check_device
./build/roboverse_bench --sizes 1000,2048,4096 --out results/gemm_baseline.json
```

The runner checks every kernel against cuBLAS, and cuBLAS against a double-precision CPU product.
It exits non-zero if any check fails, and records whether the GPU was power-capped. Run it with the
laptop charger connected.

## Layout

| Path | Contents |
|---|---|
| `include/roboverse/` | Error checks, RAII device buffers and events, timing |
| `kernels/` | GEMM variants (naive, tiled, 1D register tiling), vector add |
| `bench/` | Benchmark runner with JSON output |
| `tools/` | Device query and a minimal vector-add program |
| `docs/` | Notes |

No results are published yet. Measured numbers will be added with their raw files in `results/`.
