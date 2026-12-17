#include "rmsnorm/rmsnorm.h"

#include "roboverse/error.h"
#include "roboverse/reduce.h"

namespace roboverse {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;

__device__ __forceinline__ float inverse_rms(float sum_of_squares, float* slots, int cols,
                                             float eps) {
  const float total = block_reduce<kWarps>(sum_of_squares, slots,
                                           [](float a, float b) { return a + b; });
  return rsqrtf(total / cols + eps);
}

__global__ void rmsnorm_kernel(const float* x, const float* weight, float* y, int cols,
                               float eps) {
  __shared__ float slots[kWarps];
  const size_t row = size_t(blockIdx.x) * cols;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < cols; i += kThreads) squares += x[row + i] * x[row + i];
  const float scale = inverse_rms(squares, slots, cols, eps);
  for (int i = threadIdx.x; i < cols; i += kThreads) y[row + i] = x[row + i] * scale * weight[i];
}

__global__ void residual_add_kernel(const float* x, const float* update, float* sum, int cols) {
  const size_t row = size_t(blockIdx.x) * cols;
  for (int i = threadIdx.x; i < cols; i += kThreads) sum[row + i] = x[row + i] + update[row + i];
}

__global__ void rmsnorm_residual_kernel(const float* x, const float* update, const float* weight,
                                        float* sum, float* y, int cols, float eps) {
  __shared__ float slots[kWarps];
  const size_t row = size_t(blockIdx.x) * cols;
  float squares = 0.0f;
  for (int i = threadIdx.x; i < cols; i += kThreads) {
    const float value = x[row + i] + update[row + i];
    sum[row + i] = value;
    squares += value * value;
  }
  const float scale = inverse_rms(squares, slots, cols, eps);
  for (int i = threadIdx.x; i < cols; i += kThreads) y[row + i] = sum[row + i] * scale * weight[i];
}

}  // namespace

void rmsnorm(const float* x, const float* weight, float* y, int rows, int cols, float eps) {
  rmsnorm_kernel<<<rows, kThreads>>>(x, weight, y, cols, eps);
  CUDA_CHECK_LAUNCH();
}

void residual_add(const float* x, const float* update, float* sum, int rows, int cols) {
  residual_add_kernel<<<rows, kThreads>>>(x, update, sum, cols);
  CUDA_CHECK_LAUNCH();
}

void rmsnorm_residual(const float* x, const float* update, const float* weight, float* sum,
                      float* y, int rows, int cols, float eps) {
  rmsnorm_residual_kernel<<<rows, kThreads>>>(x, update, weight, sum, y, cols, eps);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse
