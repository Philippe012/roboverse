#include "gemm/gemm.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {
namespace {

constexpr int kBlockRows = 128;
constexpr int kBlockCols = 128;
constexpr int kDepth = 16;
constexpr int kThreadRows = 8;
constexpr int kThreadCols = 8;
constexpr int kGridCols = kBlockCols / kThreadCols;
constexpr int kThreads = kBlockRows / kThreadRows * kGridCols;
constexpr int kLoadsPerThread = kBlockRows * kDepth / kThreads;
static_assert(kBlockRows == kBlockCols, "A and B tiles share one load loop");

__global__ void regtile_2d_kernel(const float* a, const float* b, float* c, int n) {
  __shared__ float a_tile[kBlockRows][kDepth];
  __shared__ float b_tile[kDepth][kBlockCols];

  const int tid = threadIdx.x;
  const int thread_row = tid / kGridCols * kThreadRows;
  const int thread_col = tid % kGridCols * kThreadCols;
  const int block_row = blockIdx.y * kBlockRows;
  const int block_col = blockIdx.x * kBlockCols;

  float acc[kThreadRows][kThreadCols] = {};

  for (int k0 = 0; k0 < n; k0 += kDepth) {
#pragma unroll
    for (int load = 0; load < kLoadsPerThread; ++load) {
      const int slot = load * kThreads + tid;
      const int a_row = slot / kDepth, a_col = slot % kDepth;
      const int b_row = slot / kBlockCols, b_col = slot % kBlockCols;
      int row = block_row + a_row, col = k0 + a_col;
      a_tile[a_row][a_col] = (row < n && col < n) ? a[row * n + col] : 0.0f;
      row = k0 + b_row;
      col = block_col + b_col;
      b_tile[b_row][b_col] = (row < n && col < n) ? b[row * n + col] : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kDepth; ++k) {
      float a_values[kThreadRows], b_values[kThreadCols];
#pragma unroll
      for (int i = 0; i < kThreadRows; ++i) a_values[i] = a_tile[thread_row + i][k];
#pragma unroll
      for (int j = 0; j < kThreadCols; ++j) b_values[j] = b_tile[k][thread_col + j];
#pragma unroll
      for (int i = 0; i < kThreadRows; ++i) {
#pragma unroll
        for (int j = 0; j < kThreadCols; ++j) acc[i][j] += a_values[i] * b_values[j];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kThreadRows; ++i) {
#pragma unroll
    for (int j = 0; j < kThreadCols; ++j) {
      const int row = block_row + thread_row + i, col = block_col + thread_col + j;
      if (row < n && col < n) c[row * n + col] = acc[i][j];
    }
  }
}

}  // namespace

void regtile_2d(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlockCols), ceil_div(n, kBlockRows));
  regtile_2d_kernel<<<grid, kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
