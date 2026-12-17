#pragma once

#include <algorithm>
#include <chrono>
#include <vector>

#include "roboverse/device.h"

namespace roboverse {

struct Timing {
  double median_ms;
  double min_ms;
  double max_ms;
};

struct TimingOptions {
  int batches = 5;
  int launches_per_batch = 10;
  double warmup_ms = 200.0;
};

template <typename Launch>
Timing time_launches(Launch&& launch, const TimingOptions& options) {
  using Clock = std::chrono::steady_clock;
  const auto warmup_start = Clock::now();
  do {
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
  } while (std::chrono::duration<double, std::milli>(Clock::now() - warmup_start).count() <
           options.warmup_ms);

  Event start, stop;
  std::vector<double> samples;
  for (int batch = 0; batch < options.batches; ++batch) {
    start.record();
    for (int i = 0; i < options.launches_per_batch; ++i) launch();
    stop.record();
    stop.wait();
    samples.push_back(stop.ms_since(start) / options.launches_per_batch);
  }
  std::sort(samples.begin(), samples.end());
  return {samples[samples.size() / 2], samples.front(), samples.back()};
}

}  // namespace roboverse
