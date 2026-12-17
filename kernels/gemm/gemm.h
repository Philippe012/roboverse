#pragma once

namespace roboverse::gemm {

// C = A * B for row-major n x n FP32 matrices on the device.
using Fp32Kernel = void (*)(const float* a, const float* b, float* c, int n);

void naive(const float* a, const float* b, float* c, int n);
void tiled(const float* a, const float* b, float* c, int n);
void regtile_1d(const float* a, const float* b, float* c, int n);
void regtile_2d(const float* a, const float* b, float* c, int n);
void vectorized(const float* a, const float* b, float* c, int n);
void async(const float* a, const float* b, float* c, int n);
void warp_tiled(const float* a, const float* b, float* c, int n);

}  // namespace roboverse::gemm
