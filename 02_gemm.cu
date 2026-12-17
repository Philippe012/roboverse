// 02_gemm.cu
// Goal: matrix multiplication C = A * B (all N x N, row-major, FP32).
// Three versions, timed fairly and checked for correctness:
//   1. naive  - every thread reads straight from slow global memory (VRAM)
//   2. tiled  - threads share data through fast on-chip shared memory
//   3. cuBLAS - NVIDIA's tuned library: the bar to aim for
//
// GEMM does 2*N^3 FLOPs on 3*N^2 numbers, so each number can be reused N times.
// That makes it COMPUTE-BOUND if you reuse data well. Getting that reuse is the whole game.
//
// Usage:  ./02_gemm [N] [iters]      defaults: N = 2048, iters = 10
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>
#include <cublas_v2.h>
#include "common.h"

#define CUBLAS_CHECK(call)                                                 \
    do {                                                                   \
        cublasStatus_t st_ = (call);                                       \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", int(st_),   \
                         __FILE__, __LINE__);                              \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// Tile width. Each block computes a TILE x TILE piece of C with TILE*TILE threads.
// Exercise: try 32 (32*32 = 1024 threads, the max per block) and compare.
constexpr int TILE = 32;

// ---------------------------------------------------------------------------
// 1. Naive: one thread computes one C[row][col].
//    It reads a full row of A and a full column of B from global memory.
//    Neighbouring threads read the same A row again and again -> lots of wasted traffic.
// ---------------------------------------------------------------------------
__global__ void gemm_naive(const float* A, const float* B, float* C, int N) {
    // threadIdx.x -> col, so threads next to each other in a warp read
    // neighbouring B elements = one combined ("coalesced") memory request.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

// ---------------------------------------------------------------------------
// 2. Tiled: the block walks across A and B one TILE x TILE square at a time.
//    Step 1: every thread loads ONE element of A and ONE of B into shared memory.
//    Step 2: everyone waits (__syncthreads) until the tiles are complete.
//    Step 3: every thread does TILE multiply-adds using only shared memory.
//    Result: each value is read from VRAM once per tile instead of TILE times.
// ---------------------------------------------------------------------------
__global__ void gemm_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];   // shared by all threads in this block
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;   // lives in a register: the fastest memory there is

    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;   // which column of A this thread loads
        int b_row = t * TILE + ty;   // which row of B this thread loads

        // Load (pad with 0 outside the matrix so N need not be a multiple of TILE)
        As[ty][tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();   // don't compute until the whole tile is loaded

        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            sum += As[ty][k] * Bs[k][tx];

        __syncthreads();   // don't overwrite the tile while others still read it
    }

    if (row < N && col < N) C[row * N + col] = sum;
}

// ---------------------------------------------------------------------------
// Timing helper: warm up, then average over many runs with CUDA events.
// `launch` is any function (lambda) that starts the work on the GPU.
// ---------------------------------------------------------------------------
template <typename F>
float time_ms(F launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total / iters;
}

// Largest absolute difference between two device arrays (copied to host).
double max_diff(const float* d_x, const std::vector<float>& ref, size_t count) {
    std::vector<float> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), d_x, count * sizeof(float), cudaMemcpyDeviceToHost));
    double m = 0.0;
    for (size_t i = 0; i < count; ++i) m = std::fmax(m, std::fabs(h[i] - ref[i]));
    return m;
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? std::atoi(argv[1]) : 2048;
    const int iters = (argc > 2) ? std::atoi(argv[2]) : 10;
    const size_t count = size_t(N) * N;
    const size_t bytes = count * sizeof(float);
    const double flops = 2.0 * N * N * N;   // one multiply + one add per (i, j, k)

    std::printf("GEMM  C = A * B   N = %d   (%.1f MB per matrix, %d timed runs)\n\n",
                N, bytes / 1e6, iters);

    // Random inputs in [-1, 1]. (All-ones inputs would hide indexing bugs.)
    std::vector<float> h_A(count), h_B(count);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    // ---- cuBLAS (also our reference answer) ---------------------------------
    // cuBLAS assumes COLUMN-major. A row-major matrix looks transposed to it.
    // Trick: C^T = B^T * A^T, so pass B first, then A, and the result comes out
    // as row-major C. No copies or transposes needed.
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    auto run_cublas = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                                 &alpha, d_B, N, d_A, N, &beta, d_C, N));
    };
    float ms_cublas = time_ms(run_cublas, 2, iters);

    std::vector<float> ref(count);
    CUDA_CHECK(cudaMemcpy(ref.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // Sanity check cuBLAS itself on a few spots with a CPU dot product (double precision).
    double cpu_err = 0.0;
    for (int s = 0; s < 8; ++s) {
        int r = (s * 977) % N, c = (s * 541) % N;
        double acc = 0.0;
        for (int k = 0; k < N; ++k) acc += double(h_A[size_t(r) * N + k]) * h_B[size_t(k) * N + c];
        cpu_err = std::fmax(cpu_err, std::fabs(acc - ref[size_t(r) * N + c]));
    }

    // ---- Our kernels --------------------------------------------------------
    dim3 threads(TILE, TILE);                                  // 2D block of threads
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE); // 2D grid covering C

    auto run_naive = [&] {
        gemm_naive<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK_LAUNCH();
    };
    float ms_naive = time_ms(run_naive, 2, iters);
    double err_naive = max_diff(d_C, ref, count);

    auto run_tiled = [&] {
        gemm_tiled<<<blocks, threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK_LAUNCH();
    };
    float ms_tiled = time_ms(run_tiled, 2, iters);
    double err_tiled = max_diff(d_C, ref, count);

    // ---- Report -------------------------------------------------------------
    // Small differences (~1e-4) are normal: floating-point addition order differs.
    const double tol = 1e-2;
    auto gflops = [&](float ms) { return flops / (ms * 1e-3) / 1e9; };

    std::printf("cuBLAS vs CPU spot check: max error %.2e -> %s\n\n",
                cpu_err, cpu_err < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10s %12s %12s %10s\n", "kernel", "time (ms)", "GFLOP/s", "% of cuBLAS", "check");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "naive", ms_naive, gflops(ms_naive),
                100.0 * ms_cublas / ms_naive, err_naive < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "tiled", ms_tiled, gflops(ms_tiled),
                100.0 * ms_cublas / ms_tiled, err_tiled < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "cuBLAS", ms_cublas, gflops(ms_cublas),
                100.0, "ref");
    std::printf("\nTiled speedup over naive: %.2fx\n", ms_naive / ms_tiled);
    std::printf("Laptop GPUs change clock speed with heat and power: plug in, run a few times.\n");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return 0;
}
