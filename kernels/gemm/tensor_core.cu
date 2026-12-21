#include <cuda_fp16.h>
#include <mma.h>

#include "gemm/gemm.h"
#include "roboverse/async_copy.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {
namespace {

namespace wmma = nvcuda::wmma;

constexpr int kBlockSize = 128;
constexpr int kDepth = 32;
constexpr int kFragment = 16;
constexpr int kWarpSize = 64;
constexpr int kWarpFragments = kWarpSize / kFragment;
constexpr int kWarpsPerRow = kBlockSize / kWarpSize;
constexpr int kThreads = 32 * kWarpsPerRow * kWarpsPerRow;

// Eight halves of padding per row keep fragment loads free of bank conflicts.
constexpr int kAStride = kDepth + 8;
constexpr int kBStride = kBlockSize + 8;

using OperandA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
using OperandB = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
using Accumulator = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

template <int kRows, int kCols, int kStride, int kHalvesPerCopy>
__device__ __forceinline__ void prefetch(half* tile, const half* m, int row0, int col0, int n) {
  constexpr int kCopies = kRows * kCols / kHalvesPerCopy / kThreads;
#pragma unroll
  for (int copy = 0; copy < kCopies; ++copy) {
    const int slot = (copy * kThreads + threadIdx.x) * kHalvesPerCopy;
    const int tile_row = slot / kCols, tile_col = slot % kCols;
    const int row = row0 + tile_row, col = col0 + tile_col;
    half* dst = tile + tile_row * kStride + tile_col;
    const half* src = m + row * n + col;
    const bool in_range = row < n && col < n;
    if constexpr (kHalvesPerCopy == 1) {
      *dst = in_range ? *src : __float2half(0.0f);
    } else {
      async_copy<kHalvesPerCopy * sizeof(half)>(dst, src, in_range);
    }
  }
}

// cp.async needs 4-byte alignment, so odd n copies one element at a time.
template <int kHalvesPerCopy>
__global__ void tensor_core_kernel(const half* a, const half* b, float* c, int n) {
  __shared__ __align__(16) half a_tiles[2][kBlockSize * kAStride];
  __shared__ __align__(16) half b_tiles[2][kDepth * kBStride];

  const int warp = threadIdx.x / 32;
  const int warp_row = warp / kWarpsPerRow * kWarpSize;
  const int warp_col = warp % kWarpsPerRow * kWarpSize;
  const int block_row = blockIdx.y * kBlockSize;
  const int block_col = blockIdx.x * kBlockSize;

  Accumulator acc[kWarpFragments][kWarpFragments];
#pragma unroll
  for (auto& row : acc) {
#pragma unroll
    for (Accumulator& fragment : row) wmma::fill_fragment(fragment, 0.0f);
  }

  const auto prefetch_tiles = [&](int k0, int buffer) {
    prefetch<kBlockSize, kDepth, kAStride, kHalvesPerCopy>(a_tiles[buffer], a, block_row, k0, n);
    prefetch<kDepth, kBlockSize, kBStride, kHalvesPerCopy>(b_tiles[buffer], b, k0, block_col, n);
    async_commit();
  };

  prefetch_tiles(0, 0);
  for (int k0 = 0, buffer = 0; k0 < n; k0 += kDepth, buffer ^= 1) {
    async_wait<0>();
    __syncthreads();
    if (k0 + kDepth < n) prefetch_tiles(k0 + kDepth, buffer ^ 1);

#pragma unroll
    for (int k = 0; k < kDepth; k += kFragment) {
      OperandA a_fragments[kWarpFragments];
      OperandB b_fragments[kWarpFragments];
#pragma unroll
      for (int i = 0; i < kWarpFragments; ++i) {
        wmma::load_matrix_sync(
            a_fragments[i], a_tiles[buffer] + (warp_row + i * kFragment) * kAStride + k, kAStride);
        wmma::load_matrix_sync(b_fragments[i],
                               b_tiles[buffer] + k * kBStride + warp_col + i * kFragment, kBStride);
      }
#pragma unroll
      for (int i = 0; i < kWarpFragments; ++i) {
#pragma unroll
        for (int j = 0; j < kWarpFragments; ++j) {
          wmma::mma_sync(acc[i][j], a_fragments[i], b_fragments[j], acc[i][j]);
        }
      }
    }
  }

  async_wait<0>();
  __syncthreads();
  float* staging = reinterpret_cast<float*>(a_tiles[0]) + warp * kFragment * kFragment;
#pragma unroll
  for (int i = 0; i < kWarpFragments; ++i) {
#pragma unroll
    for (int j = 0; j < kWarpFragments; ++j) {
      wmma::store_matrix_sync(staging, acc[i][j], kFragment, wmma::mem_row_major);
      __syncwarp();
      const int row0 = block_row + warp_row + i * kFragment;
      const int col0 = block_col + warp_col + j * kFragment;
#pragma unroll
      for (int slot = threadIdx.x % 32; slot < kFragment * kFragment; slot += 32) {
        const int row = row0 + slot / kFragment, col = col0 + slot % kFragment;
        if (row < n && col < n) c[row * n + col] = staging[slot];
      }
      __syncwarp();
    }
  }
}

}  // namespace

void tensor_core(const half* a, const half* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlockSize), ceil_div(n, kBlockSize));
  const auto kernel = n % 8 == 0   ? tensor_core_kernel<8>
                      : n % 2 == 0 ? tensor_core_kernel<2>
                                   : tensor_core_kernel<1>;
  kernel<<<grid, kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
