#include <algorithm>
#include <cmath>

#include "benchmarks.h"
#include "compare.h"
#include "rmsnorm/rmsnorm.h"
#include "softmax/softmax.h"

namespace roboverse::bench {
namespace {

constexpr int kElements = 1 << 24;
constexpr float kEps = 1e-6f;

// Expected values divide out the scale of each element, so errors are relative.
double max_relative_error(const std::vector<float>& actual, const std::vector<double>& expected) {
  std::vector<float> ratio(actual.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    ratio[i] = expected[i] == 0.0 ? 1.0f + actual[i] : float(actual[i] / expected[i]);
  }
  return max_abs_error(ratio, std::vector<double>(actual.size(), 1.0));
}

std::vector<double> softmax_reference(const std::vector<float>& x, int cols) {
  std::vector<double> y(x.size());
  for (size_t row = 0; row < x.size(); row += cols) {
    const double max_value = *std::max_element(&x[row], &x[row] + cols);
    double sum = 0.0;
    for (int i = 0; i < cols; ++i) sum += y[row + i] = std::exp(x[row + i] - max_value);
    for (int i = 0; i < cols; ++i) y[row + i] /= sum;
  }
  return y;
}

std::vector<double> rmsnorm_reference(const std::vector<double>& x,
                                      const std::vector<float>& weight, int cols) {
  std::vector<double> y(x.size());
  for (size_t row = 0; row < x.size(); row += cols) {
    double squares = 0.0;
    for (int i = 0; i < cols; ++i) squares += x[row + i] * x[row + i];
    const double scale = 1.0 / std::sqrt(squares / cols + kEps);
    for (int i = 0; i < cols; ++i) y[row + i] = x[row + i] * scale * weight[i];
  }
  return y;
}

// Throughput counts each input and output array once, whatever the kernel re-reads.
Result bandwidth_result(const char* kernel, const char* variant, int cols, const Timing& timing,
                        int arrays, size_t count, double error, double tolerance,
                        const Environment& env) {
  const double gbs = double(arrays) * count * sizeof(float) / timing.median_ms / 1e6;
  return {
      kernel,       variant, cols,     timing, "GB/s", gbs, 100.0 * gbs / env.peak_bandwidth_gbs,
      std::nullopt, error,   tolerance};
}

}  // namespace

std::vector<Result> bench_softmax(int cols, const TimingOptions& options, const Environment& env) {
  const int rows = std::max(1, kElements / cols);
  const size_t count = size_t(rows) * cols;
  const std::vector<float> x = random_uniform(count, 1, -10.0f, 10.0f);
  const std::vector<double> expected = softmax_reference(x, cols);
  const DeviceBuffer<float> d_x(x);
  DeviceBuffer<float> d_y(count);

  std::vector<Result> results;
  const auto measure = [&](const char* variant, auto kernel) {
    d_y.poison();
    const Timing timing =
        time_launches([&] { kernel(d_x.data(), d_y.data(), rows, cols); }, options);
    const double error = max_relative_error(d_y.to_host(), expected);
    results.push_back(
        bandwidth_result("softmax", variant, cols, timing, 2, count, error, 1e-5, env));
  };
  measure("two_pass", softmax_two_pass);
  measure("online", softmax_online);
  return results;
}

std::vector<Result> bench_rmsnorm(int cols, const TimingOptions& options, const Environment& env) {
  const int rows = std::max(1, kElements / cols);
  const size_t count = size_t(rows) * cols;
  const std::vector<float> x = random_uniform(count, 1), update = random_uniform(count, 2);
  const std::vector<float> weight = random_uniform(cols, 3, 0.5f, 1.5f);
  const DeviceBuffer<float> d_x(x), d_update(update), d_weight(weight);
  DeviceBuffer<float> d_sum(count), d_y(count);

  std::vector<double> summed(count);
  for (size_t i = 0; i < count; ++i) summed[i] = x[i] + update[i];
  const std::vector<double> expected =
      rmsnorm_reference(std::vector<double>(x.begin(), x.end()), weight, cols);
  const std::vector<double> expected_residual = rmsnorm_reference(summed, weight, cols);

  std::vector<Result> results;
  const auto measure = [&](const char* variant, int arrays, const std::vector<double>& reference,
                           auto launch) {
    d_y.poison();
    d_sum.poison();
    const Timing timing = time_launches(launch, options);
    double error = max_relative_error(d_y.to_host(), reference);
    if (&reference == &expected_residual) {
      error = std::fmax(error, max_abs_error(d_sum.to_host(), summed));
    }
    results.push_back(
        bandwidth_result("rmsnorm", variant, cols, timing, arrays, count, error, 1e-5, env));
  };
  measure("norm", 2, expected,
          [&] { rmsnorm(d_x.data(), d_weight.data(), d_y.data(), rows, cols, kEps); });
  measure("separate", 4, expected_residual, [&] {
    residual_add(d_x.data(), d_update.data(), d_sum.data(), rows, cols);
    rmsnorm(d_sum.data(), d_weight.data(), d_y.data(), rows, cols, kEps);
  });
  measure("fused", 4, expected_residual, [&] {
    rmsnorm_residual(d_x.data(), d_update.data(), d_weight.data(), d_sum.data(), d_y.data(), rows,
                     cols, kEps);
  });
  return results;
}

}  // namespace roboverse::bench
