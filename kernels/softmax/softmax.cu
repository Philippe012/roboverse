#include "softmax/softmax.h"

#include <cfloat>

#include "roboverse/error.h"
#include "roboverse/reduce.h"

namespace roboverse {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;

__global__ void two_pass_kernel(const float* x, float* y, int cols) {
  __shared__ float slots[kWarps];
  const float* row_in = x + size_t(blockIdx.x) * cols;
  float* row_out = y + size_t(blockIdx.x) * cols;

  float max_value = -FLT_MAX;
  for (int i = threadIdx.x; i < cols; i += kThreads) max_value = fmaxf(max_value, row_in[i]);
  max_value = block_reduce<kWarps>(max_value, slots, [](float a, float b) { return fmaxf(a, b); });
  __syncthreads();

  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += kThreads) sum += expf(row_in[i] - max_value);
  sum = block_reduce<kWarps>(sum, slots, [](float a, float b) { return a + b; });

  const float scale = 1.0f / sum;
  for (int i = threadIdx.x; i < cols; i += kThreads) {
    row_out[i] = expf(row_in[i] - max_value) * scale;
  }
}

// x is the running maximum, y the sum of exponentials relative to it.
__device__ __forceinline__ float2 merge(float2 a, float2 b) {
  const float max_value = fmaxf(a.x, b.x);
  return make_float2(max_value, a.y * expf(a.x - max_value) + b.y * expf(b.x - max_value));
}

__global__ void online_kernel(const float* x, float* y, int cols) {
  __shared__ float2 slots[kWarps];
  const float* row_in = x + size_t(blockIdx.x) * cols;
  float* row_out = y + size_t(blockIdx.x) * cols;

  float2 state = make_float2(-FLT_MAX, 0.0f);
  for (int i = threadIdx.x; i < cols; i += kThreads) {
    state = merge(state, make_float2(row_in[i], 1.0f));
  }
  state = block_reduce<kWarps>(state, slots, merge);

  const float scale = 1.0f / state.y;
  for (int i = threadIdx.x; i < cols; i += kThreads) {
    row_out[i] = expf(row_in[i] - state.x) * scale;
  }
}

}  // namespace

void softmax_two_pass(const float* x, float* y, int rows, int cols) {
  two_pass_kernel<<<rows, kThreads>>>(x, y, cols);
  CUDA_CHECK_LAUNCH();
}

void softmax_online(const float* x, float* y, int rows, int cols) {
  online_kernel<<<rows, kThreads>>>(x, y, cols);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse
