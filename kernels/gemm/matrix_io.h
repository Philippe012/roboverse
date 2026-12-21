#pragma once

namespace roboverse::gemm {

// kVectorized requires n % 4 == 0 so that every row starts on a 16-byte boundary.
template <bool kVectorized>
__device__ __forceinline__ float4 load4(const float* m, int row, int col, int n) {
  if (row >= n) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float* src = m + row * n + col;
  if constexpr (kVectorized) {
    return col < n ? *reinterpret_cast<const float4*>(src) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  } else {
    return make_float4(col < n ? src[0] : 0.0f, col + 1 < n ? src[1] : 0.0f,
                       col + 2 < n ? src[2] : 0.0f, col + 3 < n ? src[3] : 0.0f);
  }
}

template <bool kVectorized>
__device__ __forceinline__ void store4(float* m, int row, int col, int n, const float* values) {
  if (row >= n) return;
  float* dst = m + row * n + col;
  if constexpr (kVectorized) {
    if (col < n) {
      *reinterpret_cast<float4*>(dst) = make_float4(values[0], values[1], values[2], values[3]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (col + i < n) dst[i] = values[i];
    }
  }
}

}  // namespace roboverse::gemm
