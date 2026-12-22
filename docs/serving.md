# Serving

NVIDIA Nemotron 3 Nano 4B, a hybrid Mamba-Transformer model, served by llama.cpp v1.2.0 behind
the Roboverse gateway. The Q4_K_M file is 2.8 GB, so the model, its KV cache for four 2048-token
slots and the compute buffers fit in the 4 GB GPU with about 0.8 GB to spare.

## Results

`serving/benchmark.py` runs `llama-bench` with CUDA Graphs on and off, then starts llama-server and
the gateway and runs the load test from `serving/loadtest.py`: requests of 128 generated tokens,
at concurrency 1, 2, 4 and 8, streamed through the gateway.

<!-- serving:begin -->
NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf on NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, 2026-12-22, commit `48c2449`.

| Measure | Value |
|---|---:|
| Prompt processing (512 tokens) | 2,023 tokens/s |
| Decode (128 tokens) | 58.3 tokens/s |
| Decode without CUDA Graphs | 54.7 tokens/s |
| Decode ceiling (model bytes at peak bandwidth) | 67.7 tokens/s |
| Time to first token, one request | 573 ms |
| Peak VRAM under load | 3,245 MiB |

| Concurrency | Requests | Failed | Tokens/s | p50 latency (ms) | p95 latency (ms) | p50 TTFT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0 | 46.4 | 2,691 | 2,805 | 573 |
| 2 | 8 | 0 | 60.3 | 3,858 | 4,712 | 606 |
| 4 | 16 | 0 | 87.7 | 5,439 | 6,772 | 671 |
| 8 | 32 | 0 | 76.3 | 11,501 | 14,337 | 6,432 |
<!-- serving:end -->

- **Decode is memory-bound.** Each generated token reads every weight once, so 2.8 GB at the
  192 GB/s peak bandwidth allows at most about 68 tokens per second. Decode reaches 86% of that.
- **CUDA Graphs** capture each decode step and replay it, which removes the CPU cost of launching
  its kernels one by one; here they add 7%.
- **Concurrency.** Throughput rises to four concurrent requests, one per slot, as decode steps for
  several sequences share one pass over the weights. At eight, four requests wait in the
  gateway's line, which shows in the time to first token, and none fails.
- **VRAM stays flat** under load: llama-server allocates the KV cache for every slot at startup.
- **Time to first token** is longer than a short prompt suggests because the model starts each
  answer with a reasoning section, streamed as `reasoning_content`; the first token of that
  section counts.

## INT4 GEMV against llama.cpp

`serving/compare_gemv.py` times the Roboverse INT4 GEMV against llama.cpp's Q4_0 matrix-vector
product (`test-backend-ops perf`) on the 4096 x 14336 shape of a feed-forward projection. Q4_0
keeps 32 weights in 18 bytes, the same layout as `gemv_int4` with group size 32, so both read the
same data.

<!-- gemv:begin -->
NVIDIA GeForce RTX 3050 Ti Laptop GPU, driver 621.40, CUDA 13.2, 2026-12-22, commit `48c2449`.

| Kernel | Variant | N | Time (ms) | Throughput | % of peak | % of cuBLAS | Check |
|---|---|---:|---:|---:|---:|---:|---|
| gemv_int4 | roboverse_group_32 | 14336 | 0.212 | 156 GB/s | 81.1 | - | PASS |
| gemv_int4 | llama_cpp_q4_0 | 14336 | 0.191 | 173 GB/s | 90.3 | - | PASS |
<!-- gemv:end -->

llama.cpp is about 11% faster. It first quantizes `x` to 8-bit integers and then uses `dp4a`, which
multiplies and adds four 8-bit pairs in one instruction, where `gemv_int4` converts every weight
to float. Since the stock kernel is faster, the Roboverse kernel stays a standalone comparison
rather than a patch to a llama.cpp fork. Moving to an `x` quantized to INT8 and `dp4a` is the
change that would close the gap.

## Gateway

The design is in [architecture.md](architecture.md). To run it without Docker:

```bash
serving/build_llama_cpp.sh
serving/run_llama_server.sh &
python -m serving.gateway
```

It listens on `127.0.0.1:8000` and serves `/v1/chat/completions`, `/api/telemetry`, `/metrics`
and `/health`.
