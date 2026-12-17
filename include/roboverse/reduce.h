#pragma once

namespace roboverse {

__device__ __forceinline__ float shuffle_xor(float value, int offset) {
  return __shfl_xor_sync(0xFFFFFFFFu, value, offset);
}

__device__ __forceinline__ float2 shuffle_xor(float2 value, int offset) {
  return make_float2(shuffle_xor(value.x, offset), shuffle_xor(value.y, offset));
}

// Combines one value per lane across groups of kLanes consecutive lanes (a power of two <= 32).
template <int kLanes = 32, typename T, typename Combine>
__device__ __forceinline__ T warp_reduce(T value, Combine combine) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset /= 2) {
    value = combine(value, shuffle_xor(value, offset));
  }
  return value;
}

// Every thread of the block receives the result. warp_slots needs one shared entry per warp.
template <int kWarps, typename T, typename Combine>
__device__ __forceinline__ T block_reduce(T value, T* warp_slots, Combine combine) {
  value = warp_reduce(value, combine);
  if (threadIdx.x % 32 == 0) warp_slots[threadIdx.x / 32] = value;
  __syncthreads();
  value = warp_slots[0];
#pragma unroll
  for (int warp = 1; warp < kWarps; ++warp) value = combine(value, warp_slots[warp]);
  return value;
}

}  // namespace roboverse
