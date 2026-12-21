#pragma once

#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace roboverse::bench {

template <typename T = float>
std::vector<T> random_uniform(size_t count, unsigned seed, float low = -1.0f, float high = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uniform(low, high);
  std::vector<T> values(count);
  for (T& value : values) value = T(uniform(rng));
  return values;
}

// NaN anywhere in the output counts as infinite error.
template <typename Expected>
double max_abs_error(const std::vector<float>& actual, const std::vector<Expected>& expected) {
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double error = std::fabs(double(actual[i]) - double(expected[i]));
    if (std::isnan(error)) return std::numeric_limits<double>::infinity();
    worst = std::fmax(worst, error);
  }
  return worst;
}

}  // namespace roboverse::bench
