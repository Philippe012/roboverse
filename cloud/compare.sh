#!/usr/bin/env bash
# Serves the model with vLLM, then TensorRT-LLM, and load-tests each one.
set -euo pipefail

cd "$(dirname "$0")/.."
model="${MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16}"
cache="${HF_HOME:-$HOME/.cache/huggingface}"
port=8100

wait_ready() {
  for _ in $(seq 1 600); do
    curl -fs "http://127.0.0.1:$port/v1/models" >/dev/null && return 0
    sleep 2
  done
  echo "server did not start" >&2
  return 1
}

run() {
  local label="$1"
  shift
  docker run -d --name "roboverse-$label" --gpus all --ipc=host -p "$port:8000" \
    -v "$cache:/root/.cache/huggingface" -e HF_TOKEN="${HF_TOKEN:-}" "$@" >/dev/null
  trap 'docker rm -f "roboverse-$label" >/dev/null' RETURN
  wait_ready
  python -m serving.loadtest --url "http://127.0.0.1:$port" --model "$model" --label "$label"
}

run vllm vllm/vllm-openai:v0.35.0 --model "$model" --max-model-len 8192
run tensorrt-llm nvcr.io/nvidia/tensorrt-llm/release:1.3.0 \
  trtllm-serve "$model" --host 0.0.0.0 --port 8000 --max_seq_len 8192
