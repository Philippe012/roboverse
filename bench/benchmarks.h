#pragma once

#include <vector>

#include "report.h"

namespace roboverse::bench {

std::vector<Result> bench_gemm(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_gemm_fp16(int n, const TimingOptions& options, const Environment& env);
std::vector<Result> bench_vector_add(int n, const TimingOptions& options, const Environment& env);

}  // namespace roboverse::bench
