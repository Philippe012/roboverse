ARG CUDA_VERSION=13.3.1

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates cmake curl ninja-build \
 && rm -rf /var/lib/apt/lists/*
COPY serving/build_llama_cpp.sh /usr/local/bin/
# Four compile jobs keep nvcc within the memory of a 16 GB laptop.
ENV LLAMA_DIR=/src/llama.cpp LLAMA_CMAKE_ARGS="-DGGML_NATIVE=OFF" LLAMA_TARGETS=llama-server \
    CMAKE_BUILD_PARALLEL_LEVEL=4
RUN build_llama_cpp.sh

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/llama.cpp/build/bin/ /opt/llama/
ENV LD_LIBRARY_PATH=/opt/llama
HEALTHCHECK --interval=10s --start-period=120s CMD curl -fs http://localhost:8080/health || exit 1
ENTRYPOINT ["/opt/llama/llama-server"]
