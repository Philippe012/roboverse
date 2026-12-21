# Architecture

Roboverse has four layers. Requests move down through them; measurements move back up.

```mermaid
flowchart TB
  subgraph Applications
    web[Web dashboard]
    agent[Agent with MCP tools]
    client[OpenAI-compatible clients]
  end
  subgraph Engine[Roboverse engine]
    kernels[CUDA kernels]
    ops[PyTorch extension and Triton kernels]
    llama[llama-server]
  end
  subgraph Manager[Resource manager]
    gateway[Gateway and scheduler]
    exporter[NVML exporter]
    prom[Prometheus and Grafana]
  end
  subgraph Infra[Infrastructure]
    gpu[RTX 3050 Ti Laptop, 4 GB]
    docker[WSL2 and Docker]
    cloud[Rented GPUs]
  end
  web --> gateway
  client --> gateway
  agent --> gateway
  agent --> kernels
  gateway --> llama
  ops --> kernels
  llama --> gpu
  kernels --> gpu
  exporter --> gpu
  prom --> gateway
  prom --> exporter
  gpu --- docker
```

## Kernels

`kernels/` holds plain CUDA with a C++ interface: each kernel takes device pointers and sizes and
launches on the default stream. Three things use that one interface:

- `bench/`, a C++ runner that times each variant with CUDA events and checks it against cuBLAS,
  CUTLASS or a double-precision CPU reference before reporting it;
- `python/roboverse`, a PyTorch extension that validates tensor shapes and types and calls the same
  launch functions, tested against PyTorch in `tests/test_torch_ops.py`;
- the MCP server in `agent/`, which runs the benchmark binary for the agent.

## Serving

`llama-server` holds the model and a fixed number of slots. Each slot has its own share of the
context, so with `--ctx-size 8192 --parallel 4` a slot holds 2048 tokens. The KV cache for all
slots is allocated when the server starts, so VRAM use stays flat under load instead of growing
per request.

The gateway (`serving/gateway`) sits in front of it and decides whether a request may start:

1. It tokenizes the request with the server's own chat template and adds `max_tokens`. If the
   total is larger than a slot, it rejects the request with 400 at once, instead of letting the
   model server truncate or fail it later.
2. A request waits in a first-come, first-served line. It starts when it is first in line, a slot
   is free, and NVML reports at least `ROBOVERSE_MIN_FREE_VRAM_MIB` free. The free-VRAM check stops
   new work while another process, such as a benchmark, is using the GPU.
3. If the line is full the gateway answers 429; if the request waits longer than
   `ROBOVERSE_QUEUE_TIMEOUT_S` it answers 503. Clients get a clear signal to back off instead of a
   timeout.

The gateway reads the slot count and size from llama-server's `/props` at startup, so the two
cannot disagree. Responses stream through unchanged as server-sent events.

llama.cpp captures each decode step as a CUDA Graph and replays it, which removes the CPU cost of
launching a few hundred small kernels per token. `serving/benchmark.py` measures decode speed with
graphs on and off.

## Telemetry

`serving/gpu.py` reads utilization, VRAM, temperature, power and clocks through NVML. The gateway
serves the current sample at `/api/telemetry` for the dashboard, and `serving/exporter.py` exposes
the same values to Prometheus on port 9400 in the style of the DCGM exporter. A field the driver
does not report is left out rather than shown as zero.

## Deployment

`deploy/compose.yaml` runs the stack as six containers:

| Service | Image | Port |
|---|---|---|
| llama | built from `nvidia/cuda:13.3.1-devel`, runs on `-runtime` | internal |
| gateway | `nvidia/cuda:13.3.1-base` with Python | 8000 |
| exporter | same image as the gateway | 9400 |
| prometheus | `prom/prometheus` | 9090 |
| grafana | `grafana/grafana`, dashboard provisioned from `deploy/grafana` | 3000 |
| web | built with Node, served by nginx, which proxies `/api` and `/v1` | 8088 |
