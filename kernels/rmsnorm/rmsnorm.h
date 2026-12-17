#pragma once

namespace roboverse {

// y = x * weight / sqrt(mean(x^2) + eps), per row of a row-major rows x cols matrix.
void rmsnorm(const float* x, const float* weight, float* y, int rows, int cols, float eps);

void residual_add(const float* x, const float* update, float* sum, int rows, int cols);

// sum = x + update and y = rmsnorm(sum) in one kernel.
void rmsnorm_residual(const float* x, const float* update, const float* weight, float* sum,
                      float* y, int rows, int cols, float eps);

}  // namespace roboverse
