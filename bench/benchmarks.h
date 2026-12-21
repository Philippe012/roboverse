#pragma once

#include <vector>

#include "report.h"

namespace roboverse::bench {

std::vector<Result> bench_gemm(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_gemm_fp16(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_vector_add(int n, const TimingOptions& options, const Environment& env);

// Row kernels use 2^24 elements split into rows of n columns.
std::vector<Result> bench_softmax(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_rmsnorm(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_gemv_int4(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_attention(int seq, const TimingOptions& options, const Environment& env);

}  // namespace roboverse::bench
