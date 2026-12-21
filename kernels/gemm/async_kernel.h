#pragma once

#include "gemm/matrix_io.h"
#include "roboverse/async_copy.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {

constexpr int kBlockRows = 128;
constexpr int kBlockCols = 128;
constexpr int kDepth = 16;
constexpr int kThreadRows = 8;
constexpr int kThreadCols = 8;
constexpr int kThreads = (kBlockRows / kThreadRows) * (kBlockCols / kThreadCols);

// One extra float4 per thread tile puts the rows read by a warp in different banks.
constexpr int kSkew = 4;
constexpr int kATileSize = kBlockRows * kDepth + kBlockRows / kThreadRows * kSkew;
__device__ __forceinline__ int a_tile_index(int row, int k) {
  return row * kDepth + row / kThreadRows * kSkew + k;
}

template <bool kVectorized>
__device__ __forceinline__ void prefetch4(float* dst, const float* m, int row, int col, int n) {
  const float* src = m + row * n + col;
  if constexpr (kVectorized) {
    async_copy<16>(dst, src, row < n && col < n);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) async_copy<4>(dst + i, src + i, row < n && col + i < n);
  }
}

template <bool kVectorized>
__device__ __forceinline__ void prefetch_tiles(const float* a, const float* b, int n, int k0,
                                               float* a_tile, float* b_tile) {
  const int block_row = blockIdx.y * kBlockRows;
  const int block_col = blockIdx.x * kBlockCols;
#pragma unroll
  for (int load = 0; load < kBlockRows * kDepth / 4 / kThreads; ++load) {
    const int slot = (load * kThreads + threadIdx.x) * 4;
    const int a_row = slot / kDepth, a_col = slot % kDepth;
    prefetch4<kVectorized>(a_tile + a_tile_index(a_row, a_col), a, block_row + a_row, k0 + a_col,
                           n);
  }
#pragma unroll
  for (int load = 0; load < kDepth * kBlockCols / 4 / kThreads; ++load) {
    const int slot = (load * kThreads + threadIdx.x) * 4;
    const int b_row = slot / kBlockCols, b_col = slot % kBlockCols;
    prefetch4<kVectorized>(b_tile + slot, b, k0 + b_row, block_col + b_col, n);
  }
  async_commit();
}

// ThreadLayout maps a thread id to the top-left corner of its tile within the block.
template <typename ThreadLayout, bool kVectorized>
__global__ void async_kernel(const float* a, const float* b, float* c, int n) {
  __shared__ __align__(16) float a_tiles[2][kATileSize];
  __shared__ __align__(16) float b_tiles[2][kDepth * kBlockCols];

  const int thread_row = ThreadLayout::row(threadIdx.x);
  const int thread_col = ThreadLayout::col(threadIdx.x);
  float acc[kThreadRows][kThreadCols] = {};

  prefetch_tiles<kVectorized>(a, b, n, 0, a_tiles[0], b_tiles[0]);
  for (int k0 = 0, buffer = 0; k0 < n; k0 += kDepth, buffer ^= 1) {
    async_wait<0>();
    __syncthreads();
    if (k0 + kDepth < n) {
      prefetch_tiles<kVectorized>(a, b, n, k0 + kDepth, a_tiles[buffer ^ 1], b_tiles[buffer ^ 1]);
    }

    const float* a_tile = a_tiles[buffer] + a_tile_index(thread_row, 0);
    const float* b_tile = b_tiles[buffer] + thread_col;
#pragma unroll
    for (int k = 0; k < kDepth; ++k) {
      float b_values[kThreadCols];
#pragma unroll
      for (int j = 0; j < kThreadCols; j += 4) {
        *reinterpret_cast<float4*>(&b_values[j]) =
            *reinterpret_cast<const float4*>(&b_tile[k * kBlockCols + j]);
      }
#pragma unroll
      for (int i = 0; i < kThreadRows; ++i) {
        const float a_value = a_tile[i * kDepth + k];
#pragma unroll
        for (int j = 0; j < kThreadCols; ++j) acc[i][j] += a_value * b_values[j];
      }
    }
  }

  const int row = blockIdx.y * kBlockRows + thread_row;
  const int col = blockIdx.x * kBlockCols + thread_col;
#pragma unroll
  for (int i = 0; i < kThreadRows; ++i) {
#pragma unroll
    for (int j = 0; j < kThreadCols; j += 4) {
      store4<kVectorized>(c, row + i, col + j, n, &acc[i][j]);
    }
  }
}

template <typename ThreadLayout>
void launch_async(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlockCols), ceil_div(n, kBlockRows));
  const auto kernel =
      n % 4 == 0 ? async_kernel<ThreadLayout, true> : async_kernel<ThreadLayout, false>;
  kernel<<<grid, kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
