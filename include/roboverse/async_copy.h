#pragma once

namespace roboverse {

// kBytes is 4, 8 or 16. Out-of-range sources pass in_range = false and are zero-filled.
template <int kBytes>
__device__ __forceinline__ void async_copy(void* shared_dst, const void* global_src,
                                           bool in_range) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
  const int src_bytes = in_range ? kBytes : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(dst), "l"(global_src),
               "n"(kBytes), "r"(src_bytes));
}

__device__ __forceinline__ void async_commit() { asm volatile("cp.async.commit_group;"); }

// Waits until at most kPending committed groups of this thread are still in flight.
template <int kPending>
__device__ __forceinline__ void async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}

}  // namespace roboverse
