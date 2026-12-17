#include <cmath>
#include <limits>
#include <random>

#include "benchmarks.h"
#include "gemm/gemm.h"
#include "roboverse/cublas.h"

namespace roboverse::bench {
namespace {

struct Variant {
  const char* name;
  gemm::Fp32Kernel launch;
};

constexpr Variant kVariants[] = {
    {"naive", gemm::naive},
    {"tiled", gemm::tiled},
    {"regtile_1d", gemm::regtile_1d},
    {"regtile_2d", gemm::regtile_2d},
    {"vectorized", gemm::vectorized},
    {"async", gemm::async},
    {"warp_tiled", gemm::warp_tiled},
};

std::vector<float> random_matrix(int n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> matrix(size_t(n) * n);
  for (float& value : matrix) value = uniform(rng);
  return matrix;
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

double cpu_spot_check(const std::vector<float>& a, const std::vector<float>& b,
                      const std::vector<float>& c, int n) {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> index(0, n - 1);
  double worst = 0.0;
  for (int sample = 0; sample < 256; ++sample) {
    const size_t row = index(rng), col = index(rng);
    double sum = 0.0;
    for (size_t k = 0; k < size_t(n); ++k) sum += double(a[row * n + k]) * b[k * n + col];
    const double error = std::fabs(sum - c[row * n + col]);
    if (std::isnan(error)) return std::numeric_limits<double>::infinity();
    worst = std::fmax(worst, error);
  }
  return worst;
}

}  // namespace

std::vector<Result> bench_gemm(int n, const TimingOptions& options, const Environment& env) {
  const std::vector<float> a = random_matrix(n, 1), b = random_matrix(n, 2);
  const DeviceBuffer<float> d_a(a), d_b(b);
  DeviceBuffer<float> d_c(a.size());
  const double flops = 2.0 * n * n * n;
  const double tolerance = 2.0 * n * std::numeric_limits<float>::epsilon();

  const auto make_result = [&](const char* name, const Timing& timing, double cublas_ms,
                               double error) {
    const double gflops = flops / timing.median_ms / 1e6;
    return Result{"gemm_fp32",
                  name,
                  n,
                  timing,
                  "GFLOP/s",
                  gflops,
                  100.0 * gflops / env.peak_fp32_gflops,
                  100.0 * cublas_ms / timing.median_ms,
                  error,
                  tolerance};
  };

  const CublasHandle cublas;
  const float alpha = 1.0f, beta = 0.0f;
  d_c.poison();
  // cuBLAS is column-major, so swapping A and B yields the row-major product.
  const Timing reference_timing = time_launches(
      [&] {
        CUBLAS_CHECK(cublasSgemm(cublas.get(), CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                                 d_b.data(), n, d_a.data(), n, &beta, d_c.data(), n));
      },
      options);
  const std::vector<float> reference = d_c.to_host();
  const double cublas_ms = reference_timing.median_ms;

  std::vector<Result> results;
  for (const Variant& variant : kVariants) {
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

}  // namespace roboverse::bench
