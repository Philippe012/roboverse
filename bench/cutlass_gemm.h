#pragma once

#include <cuda_fp16.h>

namespace roboverse::bench {

// Row-major n x n CUTLASS reference GEMMs, used only for comparison.
void cutlass_simt(const float* a, const float* b, float* c, int n);
void cutlass_tensor_op(const half* a, const half* b, float* c, int n);

// The Tensor Core kernel needs 16-byte aligned rows.
constexpr bool cutlass_tensor_op_supports(int n) { return n % 8 == 0; }

}  // namespace roboverse::bench
