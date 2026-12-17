#include "benchmarks.h"
#include "compare.h"
#include "vector_add/vector_add.h"

namespace roboverse::bench {

std::vector<Result> bench_vector_add(int n, const TimingOptions& options, const Environment& env) {
  std::vector<float> a(n), b(n, 1.0f);
  for (int i = 0; i < n; ++i) a[i] = float(i % 1000) * 0.001f;
  const DeviceBuffer<float> d_a(a), d_b(b);
  DeviceBuffer<float> d_c(n);
  d_c.poison();

  const Timing timing =
      time_launches([&] { vector_add(d_a.data(), d_b.data(), d_c.data(), n); }, options);

  std::vector<float> expected(n);
  for (int i = 0; i < n; ++i) expected[i] = a[i] + b[i];
  const double max_error = max_abs_error(d_c.to_host(), expected);
  const double gbs = 3.0 * d_c.bytes() / timing.median_ms / 1e6;
  return {{"vector_add", "scalar", n, timing, "GB/s", gbs, 100.0 * gbs / env.peak_bandwidth_gbs,
           std::nullopt, max_error, 0.0}};
}

}  // namespace roboverse::bench
