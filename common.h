// common.h - small helpers shared by every program in this folder.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Every CUDA API call returns a cudaError_t.
// If you ignore it, bugs hide silently and show up later somewhere else.
// So wrap every call:   CUDA_CHECK(cudaMalloc(&ptr, bytes));
#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err_ = (call);                                        \
        if (err_ != cudaSuccess) {                                        \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n  -> %s\n",     \
                         cudaGetErrorName(err_), __FILE__, __LINE__,      \
                         cudaGetErrorString(err_));                       \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

// A kernel launch  kernel<<<blocks, threads>>>(...)  returns nothing.
// Bad launch settings (too many threads, etc.) are only reported here,
// so call this right after every launch.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())
