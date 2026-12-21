#include "gemm/gemm.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {
namespace {

constexpr int kTile = 16;

__global__ void tiled_kernel(const float* a, const float* b, float* c, int n) {
  __shared__ float a_tile[kTile][kTile];
  __shared__ float b_tile[kTile][kTile];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * kTile + ty;
  const int col = blockIdx.x * kTile + tx;
  float sum = 0.0f;

  for (int k0 = 0; k0 < n; k0 += kTile) {
    const int a_col = k0 + tx;
    const int b_row = k0 + ty;
    a_tile[ty][tx] = (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
    b_tile[ty][tx] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kTile; ++k) sum += a_tile[ty][k] * b_tile[k][tx];
    __syncthreads();
  }

  if (row < n && col < n) c[row * n + col] = sum;
}

}  // namespace

void tiled(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kTile), ceil_div(n, kTile));
  tiled_kernel<<<grid, dim3(kTile, kTile)>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
