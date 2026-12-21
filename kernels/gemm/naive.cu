#include "gemm/gemm.h"
#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse::gemm {
namespace {

constexpr int kBlock = 16;

__global__ void naive_kernel(const float* a, const float* b, float* c, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || col >= n) return;

  float sum = 0.0f;
  for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
  c[row * n + col] = sum;
}

}  // namespace

void naive(const float* a, const float* b, float* c, int n) {
  const dim3 grid(ceil_div(n, kBlock), ceil_div(n, kBlock));
  naive_kernel<<<grid, dim3(kBlock, kBlock)>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse::gemm
