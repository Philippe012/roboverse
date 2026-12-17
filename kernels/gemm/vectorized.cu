#include "gemm/gemm.h"
#include "gemm/matrix_io.h"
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
constexpr int kLoadsPerThread = kBlockRows * kDepth / 4 / kThreads;
static_assert(kBlockRows == kBlockCols, "A and B tiles share one load loop");

template <bool kVectorized>
__global__ void vectorized_kernel(const float* a, const float* b, float* c, int n) {
  // A is stored transposed so a thread's rows are contiguous in shared memory.
  __shared__ __align__(16) float a_tile[kDepth][kBlockRows];
  __shared__ __align__(16) float b_tile[kDepth][kBlockCols];

  const int tid = threadIdx.x;
  const int thread_row = tid / kGridCols * kThreadRows;
  const int thread_col = tid % kGridCols * kThreadCols;
  const int block_row = blockIdx.y * kBlockRows;
  const int block_col = blockIdx.x * kBlockCols;

  float acc[kThreadRows][kThreadCols] = {};

  for (int k0 = 0; k0 < n; k0 += kDepth) {
#pragma unroll
    for (int load = 0; load < kLoadsPerThread; ++load) {
      const int slot = (load * kThreads + tid) * 4;
      const int a_row = slot / 4 % kBlockRows, a_col = slot / 4 / kBlockRows * 4;
      const int b_row = slot / kBlockCols, b_col = slot % kBlockCols;
      const float4 a4 = load4<kVectorized>(a, block_row + a_row, k0 + a_col, n);
      a_tile[a_col + 0][a_row] = a4.x;
      a_tile[a_col + 1][a_row] = a4.y;
      a_tile[a_col + 2][a_row] = a4.z;
      a_tile[a_col + 3][a_row] = a4.w;
      *reinterpret_cast<float4*>(&b_tile[b_row][b_col]) =
          load4<kVectorized>(b, k0 + b_row, block_col + b_col, n);
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kDepth; ++k) {
      float a_values[kThreadRows], b_values[kThreadCols];
#pragma unroll
      for (int i = 0; i < kThreadRows; i += 4) {
        *reinterpret_cast<float4*>(&a_values[i]) =
            *reinterpret_cast<const float4*>(&a_tile[k][thread_row + i]);
      }
#pragma unroll
      for (int j = 0; j < kThreadCols; j += 4) {
        *reinterpret_cast<float4*>(&b_values[j]) =
            *reinterpret_cast<const float4*>(&b_tile[k][thread_col + j]);
      }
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
    for (int j = 0; j < kThreadCols; j += 4) {
      store4<kVectorized>(c, block_row + thread_row + i, block_col + thread_col + j, n,
                          &acc[i][j]);
    }
  }
}

}  // namespace

void vectorized(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlockCols), ceil_div(n, kBlockRows));
  const auto kernel = n % 4 == 0 ? vectorized_kernel<true> : vectorized_kernel<false>;
  kernel<<<grid, kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
