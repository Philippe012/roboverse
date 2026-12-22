# Roboverse

**Fast GPU kernels for running language models, measured on a 4 GB laptop GPU and used to serve a
real model.**

![Roboverse dashboard](docs/images/overview.png)

Roboverse is a study in making a small GPU fast. It contains hand-written CUDA kernels for the
operations that dominate language-model inference, a serving stack that runs NVIDIA Nemotron 3 Nano
4B behind an OpenAI-compatible API, and the tooling to prove every number: correctness checks,
profiler data, monitoring and a web dashboard.

Every figure in this README was measured on one laptop and is stored in [`results/`](results).
Each kernel passes a correctness check before it is timed.

## Highlights

| Result | What it means |
|---|---|
| **97% of cuBLAS** | The hand-written FP32 matrix multiply nearly matches NVIDIA's own library, up from 11% for the first version. |
| **15.4 TFLOP/s** | The FP16 Tensor Core matrix multiply reaches 91% of cuBLAS. |
| **85% of memory bandwidth** | The 4-bit quantized matrix-vector kernel, the operation that limits text generation speed, reads memory near the hardware limit. |
| **58 tokens/s** | Nemotron 3 Nano 4B generates text at 86% of the speed the memory bandwidth allows, with no failed requests under load. |

## What is inside

| Part | What it does | Details |
|---|---|---|
| **CUDA kernels** | Matrix multiply in seven steps from naive to near cuBLAS, Tensor Cores, quantized matrix-vector, softmax, RMSNorm and attention | [GEMM](docs/gemm.md), [LLM kernels](docs/llm_kernels.md) |
| **Python and Triton** | The same kernels callable from PyTorch, and Triton versions compared side by side | [Triton](docs/triton.md) |
| **Serving** | llama.cpp serving the model behind a gateway that queues requests, protects GPU memory and reports metrics | [Serving](docs/serving.md), [Architecture](docs/architecture.md) |
| **Agent** | An AI agent that answers questions by running benchmarks and reading GPU telemetry through MCP tools | [agent/](agent) |
| **Dashboard and monitoring** | A web dashboard with live GPU data, a chat playground and an in-browser WebGPU benchmark, plus Prometheus and Grafana | [web/](web), [deploy/](deploy) |

## Screenshots

| Kernel results | Chat playground |
|---|---|
| ![Kernel results](docs/images/kernels.png) | ![Chat playground](docs/images/playground.png) |
| **Live GPU telemetry** | **WebGPU benchmark in Chrome** |
| ![Live GPU telemetry](docs/images/live.png) | ![WebGPU benchmark in Chrome](docs/images/webgpu.png) |
| **Grafana during a load test** | **Prometheus: tokens generated per second** |
| ![Grafana during a load test](docs/images/grafana.png) | ![Prometheus: tokens generated per second](docs/images/prometheus.png) |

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

| Serving: Nemotron 3 Nano 4B, Q4_K_M | Measured |
|---|---:|
| Prompt processing | 2,023 tokens/s |
| Text generation, one request | 58.3 tokens/s |
| Generation limit set by memory bandwidth | 67.7 tokens/s |
| Throughput, 4 requests at once | 87.7 tokens/s |
| Time to first token, one request | 573 ms |

The same matrix multiply written in CUDA and in Triton, next to cuBLAS (N = 4096):

![CUDA, Triton and cuBLAS](docs/images/triton.png)

Full tables for every size and variant, with profiler measurements and explanations, are in
[`docs/`](docs).

## Try it

You need an NVIDIA GPU with a recent driver. The steps below were run on Windows 11 with WSL2
Ubuntu 24.04 and Docker Desktop.

### Run the full stack with Docker

Download the model once (2.8 GB):

```bash
mkdir -p ~/models && curl -L -o ~/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf \
  https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/resolve/main/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
```

Start everything (the first start compiles llama.cpp and takes about 20 minutes):

```bash
git clone https://github.com/Philippe012/roboverse.git && cd roboverse
MODELS_DIR=~/models docker compose -f deploy/compose.yaml up -d
```

| Open | Address |
|---|---|
| Dashboard | http://localhost:8088 |
| Grafana | http://localhost:3000/d/roboverse |
| Prometheus | http://localhost:9090 |
| API | http://localhost:8000/v1/chat/completions |

### Build and benchmark the kernels

Requires the CUDA Toolkit, Python 3.12 and `python3.12-dev`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cmake -S . -B build -G Ninja && cmake --build build
./build/roboverse_bench --out results/my-run.json
```

Add the PyTorch bindings and run the full test suite:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r serving/requirements.txt
pip install --no-build-isolation -e .
pytest
```

### Ask the model and the agent

With the stack running:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'

python -m agent.agent "How fast is the INT4 GEMV kernel at size 8192?"
python -m serving.loadtest --label demo --out /tmp/demo.json
```

## How the numbers are produced

- **Checked first.** Matrix multiplies are compared with cuBLAS, other kernels with PyTorch or a
  double-precision CPU result. A kernel that fails is reported as a failure, not timed.
- **Measured the same way.** Each result is the median of several timed batches after a warm-up,
  stored as JSON with the GPU, driver, CUDA version and commit.
- **Kept honest.** The tables in this README and in `docs/` are generated from `results/`, and a
  test fails if they ever disagree.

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

How a request travels through the gateway, the scheduler and the model server is described in
[docs/architecture.md](docs/architecture.md).

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop: Ampere, 4 GB, 192 GB/s, 8.7 TFLOP/s FP32 |
| Computer | Intel Core i7-12700H, 16 GB, Windows 11 with WSL2 Ubuntu 24.04 |
| Software | NVIDIA driver 621.40, CUDA 13.3, PyTorch 2.16, Triton 3.9, llama.cpp 1.2.0 |
| Tools | Nsight Compute, Nsight Systems, CUTLASS 4.9, Docker Desktop, Prometheus, Grafana |

## Repository layout

| Folder | Contents |
|---|---|
| [`kernels/`](kernels) | CUDA kernels and a GLSL matrix multiply |
| [`bench/`](bench) | Benchmark runner and the CUDA-versus-Triton comparison |
| [`python/roboverse/`](python/roboverse) | PyTorch bindings and Triton kernels |
| [`profiling/`](profiling) | Nsight Compute and Nsight Systems scripts |
| [`serving/`](serving) | llama.cpp build, gateway, scheduler, load test and GPU exporter |
| [`agent/`](agent) | MCP server and agent |
| [`web/`](web) | Dashboard, including the WebGPU benchmark |
| [`deploy/`](deploy) | Docker images, Compose stack, Prometheus and Grafana |
| [`distributed/`](distributed), [`cloud/`](cloud) | Multi-GPU training and cloud serving scripts |
| [`tests/`](tests), [`results/`](results), [`docs/`](docs) | Tests, raw measurements and write-ups |

## Limitations

- The FP32 kernels lose most of their remaining gap to cuBLAS on shared-memory bank conflicts,
  which the profiler shows. Changing how each thread reads its columns is the next step.
- llama.cpp's own 4-bit matrix-vector kernel is about 11% faster than the Roboverse version,
  because it converts the input to 8-bit integers first. Doing the same is the next step.
- The attention kernel is a straightforward FP32 version at 17% of peak; a Tensor Core version
  would follow the FP16 matrix multiply.
- Under WSL2, Vulkan reaches only a CPU renderer, so the GLSL kernel is checked for correctness but
  not timed on the GPU.
- Multi-GPU and cloud results (NCCL, DDP, vLLM and TensorRT-LLM) are not yet run. The scripts are in
  [`distributed/`](distributed) and [`cloud/`](cloud) and are tested on one GPU.
