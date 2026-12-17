#include "vector_add/vector_add.h"

#include <cstdio>

#include "roboverse/timer.h"

int main() {
  const int n = 1 << 24;
  std::vector<float> a(n), b(n, 1.0f);
  for (int i = 0; i < n; ++i) a[i] = float(i % 1000) * 0.001f;
  const roboverse::DeviceBuffer<float> d_a(a), d_b(b);
  roboverse::DeviceBuffer<float> d_c(n);

  const auto timing = roboverse::time_launches(
      [&] { roboverse::vector_add(d_a.data(), d_b.data(), d_c.data(), n); }, {});

  int mismatches = 0;
  const std::vector<float> c = d_c.to_host();
  for (int i = 0; i < n; ++i) mismatches += c[i] != a[i] + b[i];

  std::printf("vector_add n=%d  %.3f ms  %.1f GB/s  %s\n", n, timing.median_ms,
              3.0 * d_c.bytes() / timing.median_ms / 1e6, mismatches == 0 ? "PASS" : "FAIL");
  return mismatches == 0 ? 0 : 1;
}
