#include "attention/attention.h"

#include <cfloat>

#include "roboverse/error.h"
#include "roboverse/math.h"
#include "roboverse/reduce.h"

namespace roboverse {
namespace {

constexpr int kDim = kAttentionHeadDim;
constexpr int kQueryTile = 64;
constexpr int kKeyTile = 32;
constexpr int kGrid = 16;
constexpr int kThreads = kGrid * kGrid;
constexpr int kRows = kQueryTile / kGrid;
constexpr int kKeys = kKeyTile / kGrid;
constexpr int kCols = kDim / kGrid;

template <int kTileRows>
__device__ __forceinline__ void load_tile(float (*tile)[kDim], const float* m, int first_row,
                                          int seq) {
#pragma unroll
  for (int slot = threadIdx.x; slot < kTileRows * kDim / 4; slot += kThreads) {
    const int row = slot / (kDim / 4), col = slot % (kDim / 4);
    *reinterpret_cast<float4*>(&tile[row][col * 4]) =
        first_row + row < seq ? reinterpret_cast<const float4*>(m)[(first_row + row) * kDim / 4 + col]
                              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

// Threads form a 16 x 16 grid. The 16 threads of a grid row are half a warp, so statistics over
// a query row reduce with shuffles alone.
__global__ void attention_causal_kernel(const float* q, const float* k, const float* v, float* out,
                                        int seq) {
  __shared__ __align__(16) float q_tile[kQueryTile][kDim];
  __shared__ __align__(16) float k_tile[kKeyTile][kDim];
  __shared__ __align__(16) float v_tile[kKeyTile][kDim];
  __shared__ float p_tile[kQueryTile][kKeyTile];

  const size_t head_offset = size_t(blockIdx.y) * seq * kDim;
  const int first_query = blockIdx.x * kQueryTile;
  const int row0 = threadIdx.x / kGrid * kRows;
  const int key0 = threadIdx.x % kGrid * kKeys;
  const int col0 = threadIdx.x % kGrid * kCols;
  const float scale = rsqrtf(float(kDim));

  float acc[kRows][kCols] = {};
  float row_max[kRows], row_sum[kRows] = {};
#pragma unroll
  for (float& value : row_max) value = -FLT_MAX;

  load_tile<kQueryTile>(q_tile, q + head_offset, first_query, seq);

  const int last_key = min(first_query + kQueryTile, seq);
  for (int first_key = 0; first_key < last_key; first_key += kKeyTile) {
    load_tile<kKeyTile>(k_tile, k + head_offset, first_key, seq);
    load_tile<kKeyTile>(v_tile, v + head_offset, first_key, seq);
    __syncthreads();

    float scores[kRows][kKeys] = {};
#pragma unroll 8
    for (int d = 0; d < kDim; ++d) {
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
#pragma unroll
        for (int j = 0; j < kKeys; ++j) scores[i][j] += q_tile[row0 + i][d] * k_tile[key0 + j][d];
      }
    }

    float correction[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const int query = first_query + row0 + i;
      float tile_max = -FLT_MAX;
#pragma unroll
      for (int j = 0; j < kKeys; ++j) {
        const bool visible = first_key + key0 + j <= query;
        scores[i][j] = visible ? scores[i][j] * scale : -INFINITY;
        tile_max = fmaxf(tile_max, scores[i][j]);
      }
      tile_max = warp_reduce<kGrid>(tile_max, [](float a, float b) { return fmaxf(a, b); });

      const float new_max = fmaxf(row_max[i], tile_max);
      float tile_sum = 0.0f;
#pragma unroll
      for (int j = 0; j < kKeys; ++j) {
        const float p = expf(scores[i][j] - new_max);
        p_tile[row0 + i][key0 + j] = p;
        tile_sum += p;
      }
      tile_sum = warp_reduce<kGrid>(tile_sum, [](float a, float b) { return a + b; });

      correction[i] = expf(row_max[i] - new_max);
      row_sum[i] = row_sum[i] * correction[i] + tile_sum;
      row_max[i] = new_max;
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kRows; ++i) {
#pragma unroll
      for (int j = 0; j < kCols; ++j) acc[i][j] *= correction[i];
    }
#pragma unroll 8
    for (int key = 0; key < kKeyTile; ++key) {
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
#pragma unroll
        for (int j = 0; j < kCols; ++j) {
          acc[i][j] += p_tile[row0 + i][key] * v_tile[key][col0 + j];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const int query = first_query + row0 + i;
    if (query >= seq) continue;
    const float inverse_sum = 1.0f / row_sum[i];
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      out[head_offset + size_t(query) * kDim + col0 + j] = acc[i][j] * inverse_sum;
    }
  }
}

}  // namespace

void attention_causal(const float* q, const float* k, const float* v, float* out, int heads,
                      int seq) {
  const dim3 grid(ceil_div(seq, kQueryTile), heads);
  attention_causal_kernel<<<grid, kThreads>>>(q, k, v, out, seq);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse
