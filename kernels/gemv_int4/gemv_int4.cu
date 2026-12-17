#include "gemv_int4/gemv_int4.h"

#include "roboverse/error.h"
#include "roboverse/math.h"
#include "roboverse/reduce.h"

namespace roboverse {
namespace {

constexpr int kChunk = 32;
constexpr int kRowsPerWarp = 4;
constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;

__device__ __forceinline__ float dot8(uint32_t packed, const float* x) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += float(int(packed >> (4 * i) & 0xF) - 8) * x[i];
  return sum;
}

// A warp owns kRowsPerWarp rows, so each value of x is loaded once and used for all of them.
__global__ void gemv_int4_kernel(const uint32_t* weights, const half* scales, const float* x,
                                 float* y, int rows, int cols, int group_size) {
  const int first_row = (blockIdx.x * kWarps + threadIdx.x / 32) * kRowsPerWarp;
  const int lane = threadIdx.x % 32;
  const int chunks = cols / kChunk;
  const int groups = cols / group_size;
  const int chunks_per_group = group_size / kChunk;
  const uint4* chunk_weights = reinterpret_cast<const uint4*>(weights);
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float sums[kRowsPerWarp] = {};
  for (int chunk = lane; chunk < chunks; chunk += 32) {
    float x_values[kChunk];
#pragma unroll
    for (int i = 0; i < kChunk / 4; ++i) {
      *reinterpret_cast<float4*>(&x_values[4 * i]) = x4[chunk * (kChunk / 4) + i];
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const size_t row = first_row + r;
      if (row >= size_t(rows)) continue;
      const uint4 packed = chunk_weights[row * chunks + chunk];
      const float dot = dot8(packed.x, x_values) + dot8(packed.y, x_values + 8) +
                        dot8(packed.z, x_values + 16) + dot8(packed.w, x_values + 24);
      sums[r] += __half2float(scales[row * groups + chunk / chunks_per_group]) * dot;
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const float total = warp_reduce(sums[r], [](float a, float b) { return a + b; });
    if (lane == 0 && first_row + r < rows) y[first_row + r] = total;
  }
}

}  // namespace

void gemv_int4(const uint32_t* weights, const half* scales, const float* x, float* y, int rows,
               int cols, int group_size) {
  const int blocks = ceil_div(rows, kRowsPerWarp * kWarps);
  gemv_int4_kernel<<<blocks, kThreads>>>(weights, scales, x, y, rows, cols, group_size);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse
