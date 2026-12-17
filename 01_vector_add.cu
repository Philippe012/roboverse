// 01_vector_add.cu
// Goal: learn the 5 steps every CUDA program follows, and see a MEMORY-BOUND kernel.
//
//   1. Prepare data on the CPU ("host")
//   2. Allocate memory on the GPU ("device")
//   3. Copy host -> device
//   4. Launch a kernel (many threads run the same function)
//   5. Copy device -> host and check the result
//
// c[i] = a[i] + b[i] does 1 addition per 12 bytes moved (read a, read b, write c).
// So the GPU spends its time waiting on memory, not computing.
// Your result in GB/s should land close to your card's peak bandwidth (~192 GB/s).
#include <cmath>
#include <vector>
#include "common.h"

// __global__ = a "kernel": runs on the GPU, launched from the CPU.
// Every thread runs this same function on a different element.
__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    // Threads are grouped into blocks. This gives each thread a unique global index:
    //   blockIdx.x  = which block am I in
    //   blockDim.x  = threads per block
    //   threadIdx.x = my position inside the block
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // The last block may have more threads than elements left, so guard it.
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 24;                         // 16,777,216 elements
    const size_t bytes = size_t(n) * sizeof(float); // 64 MB per array

    // ---- 1. Host data -------------------------------------------------------
    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; ++i) {
        h_a[i] = float(i % 1000) * 0.001f;
        h_b[i] = 1.0f;
    }

    // ---- 2. Device memory ---------------------------------------------------
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // ---- 3. Host -> device --------------------------------------------------
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    // ---- 4. Launch ----------------------------------------------------------
    // 256 threads per block is a good default (a multiple of the 32-thread warp).
    // Round up so every element gets a thread.
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    // Warm-up launch: the first launch pays one-time startup costs.
    // Never time it.
    vector_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Time many launches with CUDA events (they measure GPU time, not CPU time).
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int iters = 50;
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; ++it) {
        vector_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    }
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));   // wait until the GPU is done

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    float ms = total_ms / iters;

    // Effective bandwidth = bytes moved / time. We move 3 arrays (2 reads + 1 write).
    double gbs = 3.0 * bytes / (ms * 1e-3) / 1e9;

    // ---- 5. Device -> host and verify ---------------------------------------
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int i = 0; i < n; ++i)
        max_err = std::fmax(max_err, std::fabs(h_c[i] - (h_a[i] + h_b[i])));

    std::printf("vector_add on %d elements\n", n);
    std::printf("  launch     : %d blocks x %d threads\n", blocks, threads);
    std::printf("  time       : %.3f ms (average of %d runs)\n", ms, iters);
    std::printf("  bandwidth  : %.1f GB/s  <- compare with your peak from 00_check_device\n", gbs);
    std::printf("  max error  : %g  -> %s\n", max_err, max_err == 0.0 ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
