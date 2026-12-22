# Roboverse

GPU kernels and LLM serving, built and measured on a 4 GB laptop GPU.

Roboverse is a set of CUDA kernels for the operations that dominate language-model inference
(matrix multiplication, quantized matrix-vector products, softmax, normalization and attention),
each checked against a trusted reference and measured against the vendor library and the hardware
limit. On top of them sits a working serving stack: a real model behind an OpenAI-compatible
gateway with admission control, an agent that uses the system through MCP tools, monitoring, and a
web dashboard.

All figures below were measured on the machine described under [Environment](#environment) and
are read from the files in [`results/`](results).

- **FP32 matrix multiply at 97% of cuBLAS** (N = 4096), from a naive kernel at 11%, through
  register tiling, vectorized loads, `cp.async` double buffering and warp tiling.
- **FP16 Tensor Core matrix multiply at 91% of cuBLAS**, written with WMMA.
- **INT4 matrix-vector product at 85% of peak memory bandwidth**, the operation that sets decode
  speed for quantized models.
- **Nemotron 3 Nano 4B decodes at 58 tokens per second**, 86% of the limit set by memory bandwidth,
  with flat VRAM and no failed requests at 8 concurrent clients.

## Screenshots

![Dashboard overview](docs/images/overview.png)

| Kernel results | Model playground |
|---|---|
| ![Kernel results](docs/images/kernels.png) | ![Model playground](docs/images/playground.png) |
| **Grafana during a load test** | **CUDA, Triton and cuBLAS** |
| ![Grafana during a load test](docs/images/grafana.png) | ![CUDA, Triton and cuBLAS](docs/images/triton.png) |

## Architecture

```mermaid
flowchart TB
  subgraph Applications
    web[Web dashboard]
    agent[Agent with MCP tools]
    client[OpenAI-compatible clients]
  end
  subgraph Engine[Roboverse engine]
    kernels[CUDA kernels]
    ops[PyTorch and Triton ops]
    llama[llama.cpp server]
  end
  subgraph Manager[Resource manager]
    gateway[Gateway and VRAM-aware scheduler]
    telemetry[NVML telemetry]
    monitoring[Prometheus and Grafana]
  end
  subgraph Infrastructure
    gpu[RTX 3050 Ti Laptop GPU]
    docker[WSL2 and Docker]
    cloud[Rented GPUs]
  end
  Applications --> Engine
  Engine --> Manager
  Manager --> Infrastructure
```

How a request moves through the system is described in [docs/architecture.md](docs/architecture.md).

## Results

<!-- results:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.3, 80 W limit, 2026-12-21, commit `46f704d-dirty`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| gemm_fp32 | naive | 4096 | 258.194 | 532 GFLOP/s | 6.1 | 11.3 | PASS |
| gemm_fp32 | async | 4096 | 29.970 | 4,586 GFLOP/s | 52.8 | 97.4 | PASS |
| gemm_fp32 | cutlass | 4096 | 26.319 | 5,222 GFLOP/s | 60.2 | 110.9 | PASS |
| gemm_fp32 | cublas | 4096 | 29.194 | 4,708 GFLOP/s | 54.2 | 100.0 | PASS |
| gemm_fp16 | tensor_core | 4096 | 8.918 | 15,412 GFLOP/s | 44.4 | 91.0 | PASS |
| gemm_fp16 | cublas | 4096 | 8.116 | 16,934 GFLOP/s | 48.8 | 100.0 | PASS |
| gemv_int4 | group_32 | 8192 | 0.232 | 162 GB/s | 84.6 | - | PASS |
| softmax | online | 32768 | 1.194 | 112 GB/s | 58.6 | - | PASS |
| rmsnorm | fused | 1024 | 1.584 | 169 GB/s | 88.2 | - | PASS |
| attention | causal | 2048 | 2.996 | 1,434 GFLOP/s | 16.5 | - | PASS |
| vector_add | scalar | 16777216 | 1.166 | 173 GB/s | 89.9 | - | PASS |
<!-- results:end -->

Every kernel passes a correctness check before it is timed. Full tables for every size and variant
are in the write-ups linked below.

| Serving: Nemotron 3 Nano 4B, Q4_K_M | Measured |
|---|---:|
| Prompt processing | 2,023 tokens/s |
| Decode, one request | 58.3 tokens/s |
| Decode limit from memory bandwidth | 67.7 tokens/s |
| Throughput, 4 concurrent requests | 87.7 tokens/s |
| Time to first token, one request | 573 ms |

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop, Ampere `sm_86`, 20 SMs, 4 GB, 192 GB/s, 8.7 TFLOP/s FP32 |
| Host | Intel Core i7-12700H, 16 GB, Windows 11 with WSL2 Ubuntu 24.04 |
| Software | Driver 621.40, CUDA 13.3, g++ 13, CMake 4.5, Python 3.12, PyTorch 2.16, Triton 3.9 |
| Tools | Nsight Compute 2026.2, Nsight Systems 2026.1, CUTLASS 4.9, llama.cpp 1.2.0, Docker Desktop |

## Quick start

Requires an NVIDIA GPU, the CUDA Toolkit, `python3.12-dev` and Python 3.12. Pass
`-DCMAKE_CUDA_ARCHITECTURES=89` (for example) to build for another GPU.

```bash
# Build and check every kernel
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cmake -S . -B build -G Ninja && cmake --build build
./build/roboverse_bench --out results/my-run.json

# PyTorch bindings and tests
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r serving/requirements.txt
pip install --no-build-isolation -e .
pytest

# Serve the model and query it
serving/build_llama_cpp.sh
serving/run_llama_server.sh &
python -m serving.gateway &
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'

# Ask the agent, which answers with the MCP tools
python -m agent.agent "How fast is the INT4 GEMV kernel at size 8192?"

# Dashboard
cd web && npm ci && npm run dev
```

The full stack (model server, gateway, GPU exporter, Prometheus, Grafana and the dashboard) runs
with Docker Desktop and GPU support:

```bash
MODELS_DIR=~/models docker compose -f deploy/compose.yaml up -d
```

| Service | Address |
|---|---|
| Dashboard | http://localhost:8088 |
| Gateway | http://localhost:8000 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

## Repository layout

| Path | Contents |
|---|---|
| [`kernels/`](kernels) | CUDA kernels: GEMM variants, INT4 GEMV, softmax, RMSNorm, attention, and a GLSL GEMM |
| [`bench/`](bench) | Benchmark runner that checks, times and writes JSON; Triton comparison |
| [`python/roboverse/`](python/roboverse) | PyTorch extension and Triton kernels |
| [`profiling/`](profiling) | Nsight Compute and Nsight Systems scripts |
| [`serving/`](serving) | llama.cpp build, gateway, scheduler, load test, GPU exporter |
| [`agent/`](agent) | MCP server and tool-calling agent |
| [`web/`](web) | React dashboard, including the WebGPU benchmark |
| [`deploy/`](deploy) | Dockerfiles, Compose stack, Prometheus and Grafana configuration |
| [`distributed/`](distributed), [`cloud/`](cloud) | Multi-GPU and cloud serving scripts |
| [`tests/`](tests) | Correctness tests and a check that every published table matches `results/` |
| [`docs/`](docs), [`results/`](results) | Write-ups and raw measurements |

## Tools and techniques

- **CUDA C++**: shared-memory and register tiling ([regtile_2d.cu](kernels/gemm/regtile_2d.cu)),
  `cp.async` double buffering ([async_kernel.h](kernels/gemm/async_kernel.h)), Tensor Cores with
  WMMA ([tensor_core.cu](kernels/gemm/tensor_core.cu)), warp-shuffle reductions
  ([reduce.h](include/roboverse/reduce.h)), online softmax inside tiled attention
  ([attention.cu](kernels/attention/attention.cu)), INT4 dequantization in registers
  ([gemv_int4.cu](kernels/gemv_int4/gemv_int4.cu))
- **cuBLAS and CUTLASS** as references ([bench_gemm.cpp](bench/bench_gemm.cpp),
  [cutlass_gemm.cu](bench/cutlass_gemm.cu))
- **Nsight Compute and Nsight Systems** ([profiling/](profiling))
- **PyTorch C++ extensions** ([bindings.cpp](python/roboverse/csrc/bindings.cpp)) and **Triton**
  ([triton_ops.py](python/roboverse/triton_ops.py))
- **WebGPU (WGSL)** ([gemm.wgsl](web/src/webgpu/gemm.wgsl)) and **GLSL with Vulkan**
  ([gemm_tiled.comp](kernels/gemm/glsl/gemm_tiled.comp))
- **llama.cpp, FastAPI and asyncio** for serving ([gateway/](serving/gateway)), with
  **CUDA Graphs** measured on and off
- **Model Context Protocol** ([agent/server.py](agent/server.py))
- **NVML, Prometheus and Grafana** ([exporter.py](serving/exporter.py), [deploy/](deploy))
- **NCCL and PyTorch DDP** ([distributed/](distributed)); **vLLM and TensorRT-LLM**
  ([cloud/](cloud))
- **React, TypeScript and Vite** ([web/](web)); **Docker Compose** and **GitHub Actions**

## Write-ups

- [GEMM](docs/gemm.md): every step from naive to Tensor Cores, with profiler metrics
- [LLM kernels](docs/llm_kernels.md): softmax, RMSNorm, INT4 GEMV and attention
- [Triton](docs/triton.md): the same kernels in Triton, side by side with CUDA
- [WebGPU and GLSL](docs/portable_gemm.md): the tiled GEMM in two portable APIs
- [Serving](docs/serving.md): model speed, load test, CUDA Graphs, and INT4 GEMV against llama.cpp
- [Architecture](docs/architecture.md): how the gateway, scheduler and telemetry fit together

## Limitations and next steps

- The FP32 kernels lose most of their remaining gap to cuBLAS on shared-memory bank conflicts,
  which the profiler shows; interleaving the columns each thread owns is the next change.
- llama.cpp's Q4_0 matrix-vector product is about 11% faster than the INT4 GEMV here, because it
  quantizes the input to INT8 and uses `dp4a`. Adopting that is the next step for the kernel.
- The attention kernel is a teaching version: FP32, head dimension 64, forward only, at 17% of
  FP32 peak. A Tensor Core version would follow the FP16 GEMM.
- Under WSL2 Vulkan reaches only a CPU renderer, so the GLSL GEMM is verified for correctness but
  not timed on the GPU.
- Multi-GPU and cloud results (NCCL AllReduce, DDP, vLLM and TensorRT-LLM) are cloud, not yet run:
  the scripts are ready and tested on one GPU.
