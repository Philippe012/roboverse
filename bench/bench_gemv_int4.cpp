#include <algorithm>
#include <cmath>
#include <string>

#include "benchmarks.h"
#include "compare.h"
#include "gemv_int4/gemv_int4.h"

namespace roboverse::bench {
namespace {

struct QuantizedMatrix {
  std::vector<uint32_t> weights;
  std::vector<half> scales;
};

QuantizedMatrix quantize(const std::vector<float>& dense, int group_size) {
  QuantizedMatrix q{std::vector<uint32_t>(dense.size() / 8),
                    std::vector<half>(dense.size() / group_size)};
  for (size_t group = 0; group < q.scales.size(); ++group) {
    const float* values = &dense[group * group_size];
    float largest = 0.0f;
    for (int i = 0; i < group_size; ++i) largest = std::fmax(largest, std::fabs(values[i]));
    q.scales[group] = half(largest / 7.0f);
    const float scale = float(q.scales[group]);
    for (int i = 0; i < group_size; ++i) {
      const int level = std::clamp(int(std::lround(values[i] / scale)), -8, 7);
      const size_t index = group * group_size + i;
      q.weights[index / 8] |= uint32_t(level + 8) << (4 * (index % 8));
    }
  }
  return q;
}

std::vector<double> gemv_reference(const QuantizedMatrix& q, const std::vector<float>& x, int rows,
                                   int group_size) {
  const size_t cols = x.size();
  std::vector<double> y(rows);
  for (size_t index = 0; index < rows * cols; ++index) {
    const int level = int(q.weights[index / 8] >> (4 * (index % 8)) & 0xF) - 8;
    y[index / cols] += double(level) * float(q.scales[index / group_size]) * x[index % cols];
  }
  return y;
}

}  // namespace

std::vector<Result> bench_gemv_int4(int n, const TimingOptions& options, const Environment& env) {
  const std::vector<float> dense = random_uniform(size_t(n) * n, 1), x = random_uniform(n, 2);
  const DeviceBuffer<float> d_x(x);
  DeviceBuffer<float> d_y(n);

  std::vector<Result> results;
  for (const int group_size : {32, 64, 128}) {
    if (n % group_size != 0) continue;
    const QuantizedMatrix q = quantize(dense, group_size);
    const DeviceBuffer<uint32_t> d_weights(q.weights);
    const DeviceBuffer<half> d_scales(q.scales);
    d_y.poison();
    const Timing timing = time_launches(
        [&] {
          gemv_int4(d_weights.data(), d_scales.data(), d_x.data(), d_y.data(), n, n, group_size);
        },
        options);
    const double error = max_abs_error(d_y.to_host(), gemv_reference(q, x, n, group_size));
    const double gbs = double(d_weights.bytes() + d_scales.bytes()) / timing.median_ms / 1e6;
    results.push_back({"gemv_int4", "group_" + std::to_string(group_size), n, timing, "GB/s", gbs,
                       100.0 * gbs / env.peak_bandwidth_gbs, std::nullopt, error,
                       2.0 * n * std::numeric_limits<float>::epsilon()});
  }
  return results;
}

}  // namespace roboverse::bench
