#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace roboverse {

// y = W * x with symmetric INT4 weights. Each nibble stores q + 8, lowest bits first, and
// W[r][c] = q * scales[r][c / group_size]. group_size is 32, 64 or 128 and divides cols.
void gemv_int4(const uint32_t* weights, const half* scales, const float* x, float* y, int rows,
               int cols, int group_size);

}  // namespace roboverse
