#!/usr/bin/env bash
# Serves the model on 127.0.0.1:8080 with all layers on the GPU.
set -euo pipefail

llama_dir="${LLAMA_DIR:-$HOME/src/llama.cpp-1.2.0}"
model="${MODEL:-$HOME/models/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf}"

exec "$llama_dir/build/bin/llama-server" --model "$model" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" \
  --n-gpu-layers 99 --ctx-size "${CTX_SIZE:-8192}" --parallel "${PARALLEL:-4}" \
  --flash-attn on --cache-ram "${CACHE_RAM_MIB:-1024}" --metrics --no-webui "$@"
