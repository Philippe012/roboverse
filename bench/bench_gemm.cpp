#include <cmath>
#include <limits>
#include <random>

#include "benchmarks.h"
#include "gemm/gemm.h"
#include "roboverse/cublas.h"

namespace roboverse::bench {
namespace {

template <typename Operand>
struct Variant {
  const char* name;
  void (*launch)(const Operand* a, const Operand* b, float* c, int n);
};

template <typename Operand>
struct Suite {
  const char* kernel;
  std::vector<Variant<Operand>> variants;
  double peak_gflops;
};

const std::vector<Variant<float>> kFp32Variants = {
    {"naive", gemm::naive},
    {"tiled", gemm::tiled},
    {"regtile_1d", gemm::regtile_1d},
    {"regtile_2d", gemm::regtile_2d},
    {"vectorized", gemm::vectorized},
    {"async", gemm::async},
    {"warp_tiled", gemm::warp_tiled},
};

const std::vector<Variant<half>> kFp16Variants = {
    {"tensor_core", gemm::tensor_core},
};

template <typename Operand>
std::vector<Operand> random_matrix(int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<Operand> matrix(size_t(n) * n);
  for (Operand& value : matrix) value = Operand(uniform(rng));
  return matrix;
}

// cuBLAS is column-major, so swapping A and B yields the row-major product.
void cublas_gemm(cublasHandle_t handle, const float* a, const float* b, float* c, int n) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, b, n, a, n, &beta, c,
                           n));
}

void cublas_gemm(cublasHandle_t handle, const half* a, const half* b, float* c, int n) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, b, CUDA_R_16F, n, a,
                            CUDA_R_16F, n, &beta, c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

double max_abs_difference(const std::vector<float>& x, const std::vector<float>& y) {
  double worst = 0.0;
  for (size_t i = 0; i < x.size(); ++i) {
    const double difference = std::fabs(double(x[i]) - y[i]);
    if (std::isnan(difference)) return std::numeric_limits<double>::infinity();
    worst = std::fmax(worst, difference);
  }
  return worst;
}

template <typename Operand>
double cpu_spot_check(const std::vector<Operand>& a, const std::vector<Operand>& b,
                      const std::vector<float>& c, int n) {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> index(0, n - 1);
  double worst = 0.0;
  for (int sample = 0; sample < 256; ++sample) {
    const size_t row = index(rng), col = index(rng);
    double sum = 0.0;
    for (size_t k = 0; k < size_t(n); ++k) {
      sum += double(float(a[row * n + k])) * float(b[k * n + col]);
    }
    const double error = std::fabs(sum - c[row * n + col]);
    if (std::isnan(error)) return std::numeric_limits<double>::infinity();
    worst = std::fmax(worst, error);
  }
  return worst;
}

template <typename Operand>
std::vector<Result> run_suite(const Suite<Operand>& suite, int n, const TimingOptions& options) {
  const auto a = random_matrix<Operand>(n, 1), b = random_matrix<Operand>(n, 2);
  const DeviceBuffer<Operand> d_a(a), d_b(b);
  DeviceBuffer<float> d_c(a.size());
  const double flops = 2.0 * n * n * n;
  const double tolerance = 2.0 * n * std::numeric_limits<float>::epsilon();

  const auto make_result = [&](const char* name, const Timing& timing, double cublas_ms,
                               double error) {
    const double gflops = flops / timing.median_ms / 1e6;
    return Result{suite.kernel,
                  name,
                  n,
                  timing,
                  "GFLOP/s",
                  gflops,
                  100.0 * gflops / suite.peak_gflops,
                  100.0 * cublas_ms / timing.median_ms,
                  error,
                  tolerance};
  };

  const CublasHandle cublas;
  d_c.poison();
  const Timing reference_timing = time_launches(
      [&] { cublas_gemm(cublas.get(), d_a.data(), d_b.data(), d_c.data(), n); }, options);
  const std::vector<float> reference = d_c.to_host();
  const double cublas_ms = reference_timing.median_ms;

  std::vector<Result> results;
  for (const Variant<Operand>& variant : suite.variants) {
    d_c.poison();
    const Timing timing = time_launches(
        [&] { variant.launch(d_a.data(), d_b.data(), d_c.data(), n); }, options);
    const double error = max_abs_difference(d_c.to_host(), reference);
    results.push_back(make_result(variant.name, timing, cublas_ms, error));
  }
  results.push_back(
      make_result("cublas", reference_timing, cublas_ms, cpu_spot_check(a, b, reference, n)));
  return results;
}

}  // namespace

std::vector<Result> bench_gemm(int n, const TimingOptions& options, const Environment& env) {
  return run_suite<float>({"gemm_fp32", kFp32Variants, env.peak_fp32_gflops}, n, options);
}

std::vector<Result> bench_gemm_fp16(int n, const TimingOptions& options, const Environment& env) {
  return run_suite<half>({"gemm_fp16", kFp16Variants, env.peak_fp16_tensor_gflops}, n, options);
}

}  // namespace roboverse::bench
