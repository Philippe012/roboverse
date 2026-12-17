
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
constexpr int TILE = 16;

// 1. Naive: one thread computes one C[row][col].
__global__ void gemm_naive(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

// 2. Tiled: the block walks across A and B one TILE x TILE square at a time.
__global__ void gemm_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];  
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;   

    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;   
        int b_row = t * TILE + ty;  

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


// 3. Register tiling: each thread computes TM = 8 outputs (a small column of C) instead of 1. A value read from the shelf (shared memory) is reused 8 times  from registers, the fastest memory there is. Block = 512 threads computing a 64 x 64 tile of C.

constexpr int BM = 64;  
constexpr int BN = 64; 
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int RT_THREADS = (BM * BN) / TM;   // 64*64/8 = 512 threads per block
static_assert(BM * BK == RT_THREADS && BK * BN == RT_THREADS,
              "each thread loads exactly one value of As and one of Bs");

__global__ void gemm_regtile(const float* A, const float* B, float* C, int N) {
    __shared__ float As[BM][BK];  
    __shared__ float Bs[BK][BN];  

    int tid = threadIdx.x;        
    int tcol = tid % BN;          
    int trow = tid / BN;           

    int blockRow = blockIdx.y * BM;  
    int blockCol = blockIdx.x * BN;

    // Where this thread loads from (one A value and one B value per step)
    int aRow = tid / BK, aCol = tid % BK;   
    int bRow = tid / BN, bCol = tid % BN;  

    float acc[TM] = {0.0f};  

    for (int k0 = 0; k0 < N; k0 += BK) {
        // 1. Load: every thread puts one A value and one B value on the shelf
        int r = blockRow + aRow, c = k0 + aCol;
        As[aRow][aCol] = (r < N && c < N) ? A[r * N + c] : 0.0f;
        r = k0 + bRow; c = blockCol + bCol;
        Bs[bRow][bCol] = (r < N && c < N) ? B[r * N + c] : 0.0f;

        __syncthreads();  

        // 2. Compute: read one B value, reuse it for all 8 of my outputs
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float b = Bs[k][tcol];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                acc[i] += As[trow * TM + i][k] * b;
        }

        __syncthreads();   // wait before the shelf is overwritten
    }

    // 3. Write my 8 results to C (skip ones outside the matrix)
    for (int i = 0; i < TM; ++i) {
        int r = blockRow + trow * TM + i, c = blockCol + tcol;
        if (r < N && c < N) C[r * N + c] = acc[i];
    }
}

// Timing helper: warm up, then average over many runs with CUDA events. & `launch` is any function (lambda) that starts the work on the GPU.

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

    //  cuBLAS (also our reference answer) 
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

    //  Our kernels 
    dim3 threads(TILE, TILE);                             
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE); 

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

    // Register-tiled kernel: 1D blocks of 512 threads, each block covers 64x64 of C
    dim3 rt_threads(RT_THREADS);
    dim3 rt_blocks((N + BN - 1) / BN, (N + BM - 1) / BM);
    auto run_regtile = [&] {
        gemm_regtile<<<rt_blocks, rt_threads>>>(d_A, d_B, d_C, N);
        CUDA_CHECK_LAUNCH();
    };
    float ms_reg = time_ms(run_regtile, 2, iters);
    double err_reg = max_diff(d_C, ref, count);

    // Report 
    const double tol = 1e-2;
    auto gflops = [&](float ms) { return flops / (ms * 1e-3) / 1e9; };

    std::printf("cuBLAS vs CPU spot check: max error %.2e -> %s\n\n",
                cpu_err, cpu_err < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10s %12s %12s %10s\n", "kernel", "time (ms)", "GFLOP/s", "% of cuBLAS", "check");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "naive", ms_naive, gflops(ms_naive),
                100.0 * ms_cublas / ms_naive, err_naive < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "regtile", ms_reg, gflops(ms_reg),
            100.0 * ms_cublas / ms_reg, err_reg < tol ? "PASS" : "FAIL");
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "cuBLAS", ms_cublas, gflops(ms_cublas),
                100.0, "ref");
    std::printf("\nTiled speedup over naive: %.2fx\n", ms_naive / ms_tiled);
    std::printf("%-8s %10.3f %12.1f %11.1f%% %10s\n", "tiled", ms_tiled, gflops(ms_tiled),
            100.0 * ms_cublas / ms_tiled, err_tiled < tol ? "PASS" : "FAIL");
    std::printf("Regtile speedup over tiled: %.2fx\n", ms_tiled / ms_reg);
    std::printf("Laptop GPUs change clock speed with heat and power: plug in, run a few times.\n");

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return 0;
}
