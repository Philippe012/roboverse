#!/usr/bin/env bash
# Builds llama.cpp v1.2.0 with CUDA into $LLAMA_DIR (default ~/src/llama.cpp-1.2.0).
set -euo pipefail

version=1.2.0
sha256=37b7738ab4410424bc0534720c39b9cfd0157f2ee99f971b2428f512c386f895
llama_dir="${LLAMA_DIR:-$HOME/src/llama.cpp-$version}"
archive="${XDG_CACHE_HOME:-$HOME/.cache}/roboverse/llama.cpp-v$version.tar.gz"

if [[ ! -d "$llama_dir" ]]; then
  mkdir -p "$(dirname "$archive")" "$(dirname "$llama_dir")"
  curl -L -C - --retry 10 -o "$archive" \
    "https://github.com/ggml-org/llama.cpp/archive/refs/tags/v$version.tar.gz"
  echo "$sha256  $archive" | sha256sum -c -
  tar xzf "$archive" -C "$(dirname "$llama_dir")"
fi

cmake -S "$llama_dir" -B "$llama_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON \
  ${LLAMA_CMAKE_ARGS:-}
cmake --build "$llama_dir/build" --target ${LLAMA_TARGETS:-llama-server llama-bench test-backend-ops}
