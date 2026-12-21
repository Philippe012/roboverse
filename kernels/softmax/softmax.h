#pragma once

namespace roboverse {

// Softmax over the last dimension of a row-major rows x cols matrix.
void softmax_two_pass(const float* x, float* y, int rows, int cols);
void softmax_online(const float* x, float* y, int rows, int cols);

}  // namespace roboverse
