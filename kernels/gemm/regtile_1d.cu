#include "gemm/gemm.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {
namespace {

constexpr int kBlockRows = 64;
constexpr int kBlockCols = 64;
constexpr int kDepth = 8;
constexpr int kThreadRows = 8;
constexpr int kThreads = kBlockRows * kBlockCols / kThreadRows;
static_assert(kBlockRows * kDepth == kThreads && kDepth * kBlockCols == kThreads,
              "each thread loads one element of each tile per step");

__global__ void regtile_1d_kernel(const float* a, const float* b, float* c, int n) {
  __shared__ float a_tile[kBlockRows][kDepth];
  __shared__ float b_tile[kDepth][kBlockCols];

  const int tid = threadIdx.x;
  const int thread_col = tid % kBlockCols;
  const int thread_row = tid / kBlockCols * kThreadRows;
  const int block_row = blockIdx.y * kBlockRows;
  const int block_col = blockIdx.x * kBlockCols;

  const int a_row = tid / kDepth;
  const int a_col = tid % kDepth;
  const int b_row = tid / kBlockCols;
  const int b_col = tid % kBlockCols;

  float acc[kThreadRows] = {};

  for (int k0 = 0; k0 < n; k0 += kDepth) {
    int row = block_row + a_row;
    int col = k0 + a_col;
    a_tile[a_row][a_col] = (row < n && col < n) ? a[row * n + col] : 0.0f;
    row = k0 + b_row;
    col = block_col + b_col;
    b_tile[b_row][b_col] = (row < n && col < n) ? b[row * n + col] : 0.0f;
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kDepth; ++k) {
      const float b_value = b_tile[k][thread_col];
#pragma unroll
      for (int i = 0; i < kThreadRows; ++i) acc[i] += a_tile[thread_row + i][k] * b_value;
    }
    __syncthreads();
  }

  const int col = block_col + thread_col;
  for (int i = 0; i < kThreadRows; ++i) {
    const int row = block_row + thread_row + i;
    if (row < n && col < n) c[row * n + col] = acc[i];
  }
}

}  // namespace

void regtile_1d(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlockCols), ceil_div(n, kBlockRows));
  regtile_1d_kernel<<<grid, kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
