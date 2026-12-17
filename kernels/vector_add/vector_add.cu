#include "vector_add/vector_add.h"

#include "roboverse/error.h"
#include "roboverse/math.h"

namespace roboverse {
namespace {

constexpr int kThreads = 256;

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

}  // namespace

void vector_add(const float* a, const float* b, float* c, int n) {
  vector_add_kernel<<<ceil_div(n, kThreads), kThreads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
}

}  // namespace roboverse
