#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Every CUDA API call returns a cudaError_t. This macro stops the program
// with a clear message if a call fails.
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

#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())